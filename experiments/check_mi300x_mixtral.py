"""Check layer 0 of Mixtral-8x7B-v0.1 on MI300X with a local Hugging Face checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.mixtral.modeling_mixtral import (
    MixtralConfig, MixtralDecoderLayer, MixtralRotaryEmbedding,
)

from check_mi300x_moe import run_fleet


PROMPT = ("At sunrise the research team opened the observatory and checked the telescope. "
          "They wrote down the temperature, calibrated the camera, and compared the images "
          "of the nearby stars with the measurements from the previous night.")
PREFIX = "model.layers.0."


def load_layer(checkpoint):
    config = MixtralConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        layer = MixtralDecoderLayer(config, layer_idx=0)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    names = [PREFIX + key for key in layer.state_dict()] + ["model.embed_tokens.weight"]
    state = {}
    for shard in sorted({index[key] for key in names}):
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as handle:
            for key in names:
                if index[key] == shard:
                    state[key] = handle.get_tensor(key).to(device="cuda", dtype=torch.bfloat16)
    embedding = state.pop("model.embed_tokens.weight")
    layer.load_state_dict({key[len(PREFIX):]: value for key, value in state.items()}, assign=True)
    return config, embedding, layer.eval()


def layer_inputs(checkpoint, config, embedding, layer):
    ids = Tokenizer.from_file(str(checkpoint / "tokenizer.json")).encode(PROMPT).ids[:32]
    if len(ids) != 32:
        raise ValueError("The fixture needs 32 causal token positions")
    tokens = torch.tensor([ids], device="cuda")
    h = F.embedding(tokens, embedding)
    positions = torch.arange(len(ids), device=h.device).unsqueeze(0)
    rope = MixtralRotaryEmbedding(config, device=h.device)(h, positions)
    mask = torch.full((1, 1, len(ids), len(ids)), float("-inf"), device=h.device, dtype=h.dtype).triu(1)
    # The checkpoint's own attention and RMSNorm produce the FFN inputs.
    captured = {}

    def record_norm(module, inputs, output):
        captured["residual"] = inputs[0][0]
        captured["x"] = output[0]

    hook = layer.post_attention_layernorm.register_forward_hook(record_norm)
    try:
        reference = layer(h, position_embeddings=rope, attention_mask=mask, position_ids=positions)
    finally:
        hook.remove()
    return ids, captured["x"], captured["residual"], reference[0]


def compare(name, actual, expected, report, *, rel_l2, row_peak):
    # Per-row peak normalisation also bounds cancellation errors near individual zeros.
    a, b = actual.float().flatten(0, -2), expected.float().flatten(0, -2)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise AssertionError(f"{name}: non-finite or unwritten elements")
    diff = a - b
    metrics = dict(max_abs=diff.abs().max().item(),
                   relative_l2=(diff.norm() / b.norm().clamp_min(1e-30)).item(),
                   max_row_peak_fraction=(diff.abs().amax(-1) / b.abs().amax(-1).clamp_min(1e-30)).max().item())
    report[name] = metrics
    print(name, metrics, flush=True)
    if metrics["relative_l2"] > rel_l2 or metrics["max_row_peak_fraction"] > row_peak:
        raise AssertionError(f"{name} exceeds relative L2 {rel_l2} or per-row peak fraction {row_peak}")


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def check(args):
    config, embedding, layer = load_layer(args.checkpoint)
    ids, x, residual, hf_out = layer_inputs(args.checkpoint, config, embedding, layer)
    torch.set_default_device("cuda")
    batch, moe = args.batch, layer.block_sparse_moe
    x, residual = x[:batch], residual[:batch]
    w13 = x.new_empty((moe.num_experts, 2 * moe.ffn_dim, moe.hidden_dim))
    for index, expert in enumerate(moe.experts):
        w13[index, :moe.ffn_dim].copy_(expert.w1.weight)
        w13[index, moe.ffn_dim:].copy_(expert.w3.weight)
    w2 = torch.stack([expert.w2.weight for expert in moe.experts])
    packed_peak = torch.cuda.max_memory_allocated()
    logits = x.new_full((batch, config.num_local_experts), float("nan"))
    result = run_fleet(x, w13, w2, residual, logits, moe.top_k, gang_w13=False,
                       gang_w2=args.gang_w2, gate_weight=moe.gate.weight)
    # Use the original, unpacked HF expert modules as the source of reference weights.
    hf_moe, ref_logits = moe(x[None])
    scores = ref_logits.float().softmax(-1)
    probs, selected = scores.topk(moe.top_k, dim=-1)
    probs = probs / probs.sum(-1, keepdim=True)
    route = torch.zeros_like(result["routing"])
    slots = torch.arange(1, moe.top_k + 1, dtype=route.dtype).expand(batch, -1)
    route.T.scatter_(1, selected, slots)
    report = {}
    direct = dict(rel_l2=0.005, row_peak=0.01)
    propagated = dict(rel_l2=0.0125, row_peak=0.025)
    compare("gate", logits, ref_logits, report, **direct)
    torch.testing.assert_close(result["routing"], route)
    active = selected.unique().int()
    count = int(result["active"][-1])
    assert count == active.numel()
    torch.testing.assert_close(result["active"][:count].sort().values, active)
    projected_probs = logits.float().gather(-1, selected).softmax(-1)
    torch.testing.assert_close(result["weights"], projected_probs, atol=1e-7, rtol=2e-6)
    compare("topk_weight", result["weights"], probs, report, **direct)
    gate_up = torch.empty_like(result["gate_up"])
    activation = torch.empty_like(result["activated"])
    down = torch.empty_like(result["down"])
    down_same_input = torch.empty_like(down)
    for e in active.tolist():
        rows, slots = torch.where(selected == e)
        expert = moe.experts[e]
        gate, up = expert.w1(x[rows]), expert.w3(x[rows])
        gate_up[rows, slots] = torch.cat((gate, up), -1)
        act = expert.act_fn(gate) * up
        activation[rows, slots] = act
        down[rows, slots] = expert.w2(act)
        down_same_input[rows, slots] = expert.w2(result["activated"][rows, slots])
    compare("w13", result["gate_up"], gate_up, report, **direct)
    compare("activation", result["activated"], activation, report, **propagated)
    compare("w2_same_input", result["down"], down_same_input, report, **direct)
    compare("w2", result["down"], down, report, **propagated)
    # Compare weighted contributions separately, since a large residual could mask an error.
    weighted = (result["down"].float() * result["weights"].unsqueeze(-1)).sum(1)
    compare("weighted_moe", weighted, hf_moe[0], report, **propagated)
    compare("combine", result["result"], residual + hf_moe[0], report, **propagated)
    compare("decoder_output", result["result"], hf_out[:batch], report, **propagated)
    mixed_slots = (route.eq(1).any(1) & route.eq(2).any(1)).nonzero().flatten().tolist()
    if batch == 32 and not mixed_slots:
        raise AssertionError("The real fixture did not exercise an expert in both slots")
    props = torch.cuda.get_device_properties(0)
    data = dict(batch=batch, w13="ordinary", w2="gang" if args.gang_w2 else "ordinary",
                checkpoint=args.checkpoint.name, layer=0, token_ids=ids[:batch],
                active_experts=active.tolist(), experts_used_in_both_slots=mixed_slots,
                ordered_top2=selected.tolist(), exact_routing=True,
                limits=dict(direct=direct, propagated=propagated),
                metrics=report, allocated_bytes_through_packing=packed_peak, input_sha256=digest(x),
                hf_w2_sha256=digest(down), hf_decoder_sha256=digest(hf_out[:batch]),
                w2_sha256=digest(result["down"]),
                output_sha256=digest(result["result"]), device=props.name, arch=props.gcnArchName,
                torch=str(torch.__version__), hip=torch.version.hip, transformers=transformers.__version__)
    if args.json:
        args.json.write_text(json.dumps(data, indent=2) + "\n")
    print(f"PASS batch={batch} W2={data['w2']} active={count} mixed_slots={mixed_slots}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 8, 32), required=True)
    parser.add_argument("--gang-w2", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    os.environ["USE_GANG"] = "1"
    check(args)
