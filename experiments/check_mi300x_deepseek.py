"""Check the first dense and routed DeepSeekMoE FFNs on real causal activations."""

import argparse
import importlib
import json
import os
import sys
import types
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from check_mi300x_mixtral import PROMPT, compare, digest
from check_mi300x_moe import single_step_kernel
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from deepseek.ffn import dense_ffn, moe_ffn, pack_dense, pack_experts

REVISION = "521d2bc4fb69a3f3ae565310fcc3b65f97af2580"
DIRECT = {"rel_l2": 0.005, "row_peak": 0.01}
PROPAGATED = {"rel_l2": 0.0125, "row_peak": 0.025}


def reference(checkpoint, layer_id):
    # Use the original checkpoint implementation for both the causal inputs and the oracle.
    package = types.ModuleType("_fleet_deepseek_reference")
    package.__path__ = [str(checkpoint)]
    sys.modules[package.__name__] = package
    source = importlib.import_module(f"{package.__name__}.modeling_deepseek")
    config = source.DeepseekConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    keys = [
        k
        for k in index
        if k == "model.embed_tokens.weight"
        or any(k.startswith(f"model.layers.{i}.") for i in range(layer_id + 1))
    ]
    state = {}
    for name in sorted({index[k] for k in keys}):
        with safe_open(checkpoint / name, framework="pt", device="cpu") as shard:
            for k in keys:
                if index[k] == name:
                    state[k] = shard.get_tensor(k).to(
                        device="cuda", dtype=torch.bfloat16
                    )
    ids = (
        Tokenizer.from_file(str(checkpoint / "tokenizer.json")).encode(PROMPT).ids[:32]
    )
    if len(ids) != 32:
        raise ValueError("expected 32 causal positions")
    positions = torch.arange(32, device="cuda")[None]
    mask = torch.full(
        (1, 1, 32, 32), float("-inf"), device="cuda", dtype=torch.bfloat16
    ).triu(1)
    h = F.embedding(
        torch.tensor([ids], device="cuda"), state.pop("model.embed_tokens.weight")
    )
    inputs = {}

    def capture(_module, args, output):
        inputs["residual"] = args[0][0]
        inputs["x"] = output[0]

    for i in range(layer_id + 1):
        # Keep the official module's RoPE buffers; replace all its parameters with real BF16 weights.
        layer = source.DeepseekDecoderLayer(config, layer_idx=i).cuda().eval()
        prefix = f"model.layers.{i}."
        layer.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
            assign=True,
        )
        hook = layer.post_attention_layernorm.register_forward_hook(capture)
        try:
            h = layer(h, attention_mask=mask, position_ids=positions, use_cache=False)[
                0
            ]
        finally:
            hook.remove()
    return config, layer.mlp, inputs["x"], inputs["residual"], h[0], ids


@torch.inference_mode()
def main(args):
    config, mlp, source_x, residual, decoder, ids = reference(
        args.checkpoint.resolve(), args.layer
    )
    b = args.batch
    x, residual, decoder = source_x[:b], residual[:b], decoder[:b]
    torch.set_default_device("cuda")
    mpk = single_step_kernel(b, round_bf16_intermediates=True)
    tensors = {
        "x": x,
        "attn_residual": residual,
        "decoder": torch.full_like(x, float("nan")),
    }

    def output(name, *shape):
        tensors[name] = torch.full(shape, float("nan"), dtype=x.dtype)

    def attach():
        return {key: mpk.attach_input(val, name=key) for key, val in tensors.items()}

    dense = mlp if args.layer == 0 else mlp.shared_experts
    hidden = x.shape[1]
    gu, w2 = pack_dense(dense)
    width = w2.shape[1]
    tensors.update(shared_w13=gu, shared_w2=w2)
    output("shared_gate_up", b, 2 * width)
    output("shared_activation", b, width)
    output("shared", b, hidden)
    if args.layer == 0:
        t = attach()
        dense_ffn(
            mpk,
            t["x"],
            t["shared_w13"],
            t["shared_w2"],
            t["shared_gate_up"],
            t["shared_activation"],
            t["shared"],
        )
    else:
        n, k, inter = (
            config.n_routed_experts,
            config.num_experts_per_tok,
            config.moe_intermediate_size,
        )
        assert (n, k, inter, config.n_shared_experts, config.norm_topk_prob) == (
            64,
            6,
            1408,
            2,
            False,
        )
        ew13, ew2 = pack_experts(mlp.experts)
        tensors.update(
            w13=ew13,
            w2=ew2,
            gate=mlp.gate.weight,
            zero=torch.zeros_like(x),
            weights=torch.full((b, k), float("nan"), dtype=torch.float32),
            slots=torch.full((n, b), -1, dtype=torch.int32),
            active=torch.full((n + 1,), -1, dtype=torch.int32),
        )
        for key, shape in [
            ("logits", (b, n)),
            ("gate_up", (b, k, 2 * inter)),
            ("activation", (b, k, inter)),
            ("down", (b, k, hidden)),
            ("routed", (b, hidden)),
            ("merged", (b, hidden)),
        ]:
            output(key, *shape)
        t = attach()
        moe_ffn(mpk, t, gang_w2=args.gang_w2, norm_topk_prob=config.norm_topk_prob)
    mpk.residual_add_layer(
        t["shared" if args.layer == 0 else "merged"], t["attn_residual"], t["decoder"]
    )
    mpk.compile()
    mpk()
    torch.cuda.synchronize()
    metrics = {}
    hashes = {}
    observed = {}

    def check(name, a, e, limits=PROPAGATED):
        compare(name, a, e, metrics, **limits)
        hashes[name] = {"fleet": digest(a), "pytorch": digest(e)}
        if args.save_outputs and name in {
            "dense",
            "shared",
            "expert_w2",
            "routed",
            "merged",
            "decoder_output",
        }:
            observed["fleet." + name] = a.contiguous().cpu()
            observed["pytorch." + name] = e.contiguous().cpu()

    gu0, gu1 = tensors["shared_gate_up"].chunk(2, -1)
    real_width = dense.down_proj.weight.shape[1]
    g, u = dense.gate_proj(x), dense.up_proj(x)
    dense_name = "dense" if args.layer == 0 else "shared"
    check(dense_name + "_gate", gu0[:, :real_width], g, DIRECT)
    check(dense_name + "_up", gu1[:, :real_width], u, DIRECT)
    check(
        dense_name + "_activation",
        tensors["shared_activation"][:, :real_width],
        F.silu(g) * u,
    )
    check(dense_name, tensors["shared"], dense(x))
    if real_width < width:
        assert not torch.count_nonzero(tensors["shared_activation"][:, real_width:])
    out = tensors["shared"]
    routes = None
    if args.layer == 1:
        logits = F.linear(x, mlp.gate.weight)
        selected, probs, _ = mlp.gate(x[None])
        order = selected.argsort(-1)
        selected, probs = selected.gather(1, order), probs.gather(1, order)
        slots = torch.zeros_like(tensors["slots"])
        slots.T.scatter_(
            1, selected, torch.arange(1, k + 1, dtype=torch.int32).expand(b, -1)
        )
        check("gate_logits", tensors["logits"], logits, DIRECT)
        if not torch.equal(slots, tensors["slots"]):
            raise AssertionError(
                f"routing differs at rows {(slots != tensors['slots']).any(0).nonzero().flatten().tolist()}"
            )
        active = selected.unique().int()
        count = int(tensors["active"][-1])
        torch.testing.assert_close(tensors["active"][:count], active)
        check("top6_probability", tensors["weights"], probs.float(), DIRECT)
        own = tensors["logits"].softmax(-1).gather(1, selected).float()
        torch.testing.assert_close(tensors["weights"], own, atol=0, rtol=0)
        projected, act, down, same = [
            torch.empty_like(tensors[key])
            for key in ("gate_up", "activation", "down", "down")
        ]
        for e in active.tolist():
            rows, slot = torch.where(selected == e)
            expert = mlp.experts[e]
            g, u = expert.gate_proj(x[rows]), expert.up_proj(x[rows])
            projected[rows, slot] = torch.cat((g, u), -1)
            a = F.silu(g) * u
            act[rows, slot] = a
            down[rows, slot] = expert.down_proj(a)
            same[rows, slot] = expert.down_proj(tensors["activation"][rows, slot])
        check("expert_w13", tensors["gate_up"], projected, DIRECT)
        check("expert_activation", tensors["activation"], act)
        check("expert_w2_same_input", tensors["down"], same, DIRECT)
        check("expert_w2", tensors["down"], down)
        ref_routed = mlp.moe_infer(x, selected.flatten(), probs.reshape(-1, 1))
        check("routed", tensors["routed"], ref_routed)
        out = tensors["merged"]
        check("merged", out, mlp(x[None])[0])
        torch.testing.assert_close(
            out, tensors["routed"] + tensors["shared"], rtol=0, atol=0
        )
        sums = probs.float().sum(-1)
        score_order = logits.softmax(-1).sort(dim=-1, descending=True).values
        routes = {
            "reference_cutoff_tie_rows": (score_order[:, k - 1] == score_order[:, k])
            .nonzero()
            .flatten()
            .tolist(),
            "probabilities_by_row": tensors["weights"].tolist(),
            "experts_by_row": selected.tolist(),
            "active_experts": active.tolist(),
            "top6_weight_sum_by_row": sums.tolist(),
            "ids_and_slots_exact": True,
            "weights_exact_on_fleet_logits": True,
        }
    torch.testing.assert_close(tensors["decoder"], out + residual, rtol=0, atol=0)
    check("decoder_output", tensors["decoder"], decoder)
    counts = Counter(
        t["task_type"]
        for t in json.loads(Path("permanent_output_dir/task_graph.json").read_text())[
            "all_tasks"
        ]
    )
    if args.layer == 1:
        assert (
            counts[175 if args.gang_w2 else 171]
            and not counts[171 if args.gang_w2 else 175]
        )
    props = torch.cuda.get_device_properties(0)
    result = {
        "layer": args.layer,
        "batch": b,
        "w2": ("gang" if args.gang_w2 else "ordinary") if args.layer else "dense",
        "revision": REVISION,
        "token_ids": ids[:b],
        "input_sha256": digest(x),
        "residual_sha256": digest(residual),
        "ffn_logical_width": real_width,
        "ffn_packed_width": width,
        "routes": routes,
        "limits": {"direct": DIRECT, "propagated": PROPAGATED},
        "metrics": metrics,
        "hashes": hashes,
        "task_counts": counts,
        "device": props.name,
        "arch": props.gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "transformers": transformers.__version__,
    }
    if args.save_outputs:
        save_file(observed, str(args.save_outputs))
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PASS", args.layer, b, result["w2"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True, choices=(1, 8, 32))
    parser.add_argument("--layer", type=int, required=True, choices=(0, 1))
    parser.add_argument("--gang-w2", action="store_true")
    parser.add_argument("--json", type=Path, default=Path("metrics.json"))
    parser.add_argument(
        "--save-outputs", type=Path, help="archive BF16 graph and PyTorch outputs"
    )
    args = parser.parse_args()
    if args.layer == 0 and args.gang_w2:
        parser.error("gang W2 applies to routed experts in layer 1")
    os.environ["USE_GANG"] = "1"
    main(args)
