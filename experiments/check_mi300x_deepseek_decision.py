"""Replay the France prompt decision on reference prefixes and inspect the actual router and lm_head inputs."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo/deepseek"))
from decoder import FleetDeepSeek
from generate import eager_generate, reference_model


class Capture:
    def __init__(self, buffers):
        self.buffers = buffers
        self.data = {k: [] for k in buffers}

    def before(self, position, count):
        pass

    def after(self, position, count):
        for k, t in self.buffers.items():
            a = t.T if k.startswith("slots.") else t
            self.data[k].append(a[:count].detach().cpu())


def relative(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def leaders(x):
    v, i = x.topk(4)
    return {"argmax": int(x.argmax()), "ids": i.tolist(), "scores": v.tolist()}


@torch.inference_mode()
def check(args):
    p = args.root
    r = json.loads((p / "transformers/generation.json").read_text())
    policy = json.loads((p / "ordinary/generation.json").read_text())
    row = r["prompts"][args.prompt]
    ids = row["prompt_ids"]
    fixed = row["generated_ids"][: args.step]
    target = load_file(p / "ordinary/logits.safetensors")[f"fixed{args.prompt}"][
        : args.step
    ]
    expected = load_file(p / "transformers/logits.safetensors")[f"free{args.prompt}"][
        : args.step
    ]
    os.environ["USE_GANG"] = "1"
    model = FleetDeepSeek(
        args.checkpoint,
        max(len(x["prompt_ids"]) for x in r["prompts"]) + r["max_new_tokens"],
        policy["page_size"],
        policy["prefill_chunk"],
        inspect_layers=True,
    )
    c = Capture(model.inspected)
    _, observed = model.generate(ids, len(fixed), None, observer=c, forced=fixed)
    if not torch.equal(observed, target):
        raise ValueError("probe changed the Fleet decision or its prefix")
    ref = reference_model(args.checkpoint)
    native = {}
    hooks = []

    def capture(key, is_tuple=False):
        def hook(module, inputs, y):
            val = y[0] if is_tuple else y
            native.setdefault(key, []).append(
                val.detach().reshape(-1, val.shape[-1]).cpu()
            )

        return hook

    for i, l in enumerate(ref.model.layers):
        hooks.append(l.register_forward_hook(capture(f"hidden.{i}", True)))
        if i:
            hooks.append(l.mlp.gate.register_forward_hook(capture(f"ids.{i}", True)))
    hooks.append(ref.model.norm.register_forward_hook(capture("final_norm")))
    try:
        _, native_logits = eager_generate(ref, ids, len(fixed), None, forced=fixed)
    finally:
        for h in hooks:
            h.remove()
    if not torch.equal(native_logits, expected):
        raise ValueError("reference probes changed the logits")
    context = torch.tensor([ids + fixed[:-1]], device="cuda")
    previous = ref.model.embed_tokens(context)
    positions = torch.arange(context.shape[1], device="cuda")[None]
    mask = torch.full(
        (1, 1, context.shape[1], context.shape[1]),
        float("-inf"),
        device="cuda",
        dtype=previous.dtype,
    ).triu(1)
    layers = []
    for i, l in enumerate(ref.model.layers):
        fh = c.data[f"hidden.{i}"]
        rh = native[f"hidden.{i}"]
        info = {
            "layer": i,
            "decision_hidden_relative_l2": relative(fh[-1][-1], rh[-1][-1]),
        }
        # Reconstruct causal attention over all valid prefix positions from Fleet's own hidden states.
        actual_res = torch.cat(c.data[f"post_attention.{i}"]).cuda()[None]
        actual_x = torch.cat(c.data[f"ffn_input.{i}"]).cuda()[None]
        att = l.self_attn(
            l.input_layernorm(previous),
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
        )[0]
        replay_res = previous + att
        actual_out = torch.cat(fh).cuda()[None]
        replay_out = actual_res + l.mlp(actual_x)
        for name, a, z in (
            ("attention_and_residual", actual_res, replay_res),
            ("post_attention_norm", actual_x, l.post_attention_layernorm(actual_res)),
            ("ffn_and_residual", actual_out, replay_out),
        ):
            delta = a.float() - z.float()
            info["same_input_" + name] = {
                "relative_l2": relative(a, z),
                "max_abs": float(delta.abs().max()),
                "worst_token_relative_l2": float(
                    (delta.norm(dim=-1) / z.float().norm(dim=-1)).max()
                ),
            }
        previous = actual_out
        if i:
            mismatch = []
            different = []
            wmax = 0
            gate_rel = 0
            pos = 0
            for x, gate, slot, w, ref_ids in zip(
                c.data[f"ffn_input.{i}"],
                c.data[f"gate.{i}"],
                c.data[f"slots.{i}"],
                c.data[f"weights.{i}"],
                native[f"ids.{i}"],
                strict=True,
            ):
                logits = gate.cuda()
                sc = logits.softmax(-1)
                picked = sc.topk(6, dim=-1, sorted=False).indices.sort(-1).values.cpu()
                actual = slot.argsort(-1, descending=True)[:, :6].flip(-1)
                assert torch.equal(
                    slot.gather(1, actual),
                    torch.arange(1, 7, dtype=slot.dtype).expand(len(slot), -1),
                )
                mismatch.extend(
                    (pos + j)
                    for j in (picked != actual).any(-1).nonzero().flatten().tolist()
                )
                different.extend(
                    (pos + j)
                    for j in (ref_ids.sort(-1).values != actual)
                    .any(-1)
                    .nonzero()
                    .flatten()
                    .tolist()
                )
                wmax = max(
                    wmax,
                    float((sc.gather(-1, actual.cuda()).float().cpu() - w).abs().max()),
                )
                gate_rel = max(
                    gate_rel, relative(logits, F.linear(x.cuda(), l.mlp.gate.weight))
                )
                pos += len(x)
            info.update(
                same_scores_expert_mismatch_positions=mismatch,
                native_expert_difference_positions=different,
                same_scores_max_abs_weight=wmax,
                same_input_max_gate_relative_l2=gate_rel,
            )
        layers.append(info)
    xf = c.data["final_norm"][-1][-1:].cuda()
    xr = native["final_norm"][-1][-1:].cuda()
    head = ref.lm_head(xf)[0].float().cpu()
    normhead = (
        ref.lm_head(ref.model.norm(c.data["hidden.27"][-1][-1:].cuda()))[0]
        .float()
        .cpu()
    )
    replay_ref = ref.lm_head(xr)[0].float().cpu()
    if not torch.equal(replay_ref, expected[-1]):
        raise ValueError("native head replay differs")
    uncached = ref(context, use_cache=False).logits[0, -1].cpu()
    result = {
        "prompt": args.prompt,
        "step": args.step,
        "context_ids": context.tolist()[0],
        "fleet": leaders(observed[-1]),
        "reference": leaders(expected[-1]),
        "torch_head_on_fleet_final_norm": leaders(head),
        "torch_norm_and_head_on_fleet_final_hidden": leaders(normhead),
        "same_input_head_relative_l2": relative(observed[-1], head),
        "same_input_head_max_abs": float((observed[-1].float() - head).abs().max()),
        "actual_final_norm_relative_l2": relative(xf, xr),
        "reference_uncached": leaders(uncached),
        "uncached_vs_cached_relative_l2": relative(uncached, expected[-1]),
        "layers": layers,
        "prefix_positions": int(context.numel()),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "layers"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt", type=int, default=0)
    p.add_argument("--step", type=int, default=6)
    check(p.parse_args())
