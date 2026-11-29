"""Compare matched traces, and replay individual operators on their captured inputs."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

STAGES = [
    "pre",
    "norm1",
    "qkv",
    "attn",
    "residual",
    "norm2",
    "gate",
    "prob",
    "up",
    "act",
    "down",
    "out",
]


def metrics(a, b):
    x, y = a.float().reshape(a.shape[0], -1), b.float().reshape(b.shape[0], -1)
    delta = x - y
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite trace")
    return (
        torch.stack(
            [
                (delta.norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-30)),
                delta.abs().amax(-1),
                delta.ne(0).sum(-1),
            ],
            dim=-1,
        )
        .cpu()
        .tolist()
    )


def norm(x, w, eps):
    t = x.float()
    return (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def pack(q, k, v, kv_heads):
    return torch.cat([t.reshape(len(t), kv_heads, -1) for t in (q, k, v)], -1).flatten(
        1
    )


def attention(config, qkv, history, cos, sin, capture=None):
    kv_heads = config.num_key_value_heads
    groups = config.num_attention_heads // kv_heads
    dim = config.hidden_size // config.num_attention_heads
    q, k, v = qkv.reshape(len(qkv), kv_heads, groups + 2, dim).split(
        (groups, 1, 1), dim=2
    )
    start = sum(len(t) for t, _ in history)

    def rotate(x):
        left, right = x.chunk(2, -1)
        return (
            x * cos[start : start + len(x), None]
            + torch.cat((-right, left), -1) * sin[start : start + len(x), None]
        )

    q = rotate(q.reshape(len(q), -1, dim)).transpose(0, 1)[None]
    k = rotate(k.squeeze(2))
    history.append((k, v.squeeze(2)))
    k, v = [
        torch.cat([pair[j] for pair in history])
        .transpose(0, 1)
        .repeat_interleave(groups, dim=0)[None]
        for j in range(2)
    ]
    scores = (q @ k.transpose(-2, -1)) * dim**-0.5
    mask = torch.ones(len(qkv), k.size(2), dtype=torch.bool, device=q.device).triu(
        start + 1
    )
    scores.masked_fill_(mask, float("-inf"))
    probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    context = probs @ v
    if capture is not None:
        # At the final decode step there is one query and every key is visible.
        capture.update(
            rotated_q=q,
            rotated_k=k,
            values=v,
            scores=scores,
            probabilities=probs,
            context=context,
        )
    return context[0].transpose(0, 1).reshape(len(qkv), -1)


def reference_operators(x, w, config, history, cos, sin):
    """Each operator below starts from the trace, including prior QKV rows and expert slots."""
    ref = {}
    ref["norm1"] = norm(x["pre"], w["input_layernorm.weight"], config.rms_norm_eps)
    ref["qkv"] = pack(
        *(
            F.linear(x["norm1"], w[f"self_attn.{v}_proj.weight"])
            for v in ("q", "k", "v")
        ),
        config.num_key_value_heads,
    )
    ref["attn"] = attention(config, x["qkv"], history, cos, sin)
    ref["residual"] = x["pre"] + F.linear(x["attn"], w["self_attn.o_proj.weight"])
    ref["norm2"] = norm(
        x["residual"], w["post_attention_layernorm.weight"], config.rms_norm_eps
    )
    ref["gate"] = F.linear(x["norm2"], w["block_sparse_moe.gate.weight"])
    probs, ids = x["gate"].float().softmax(-1).topk(2, dim=-1)
    ref["prob"] = probs / probs.sum(-1, keepdim=True)
    ref["ids"] = ids
    ref["up"] = torch.empty_like(x["up"])
    ref["down"] = torch.empty_like(x["down"])
    left, right = x["up"].chunk(2, -1)
    ref["act"] = F.silu(left) * right
    summed = torch.zeros_like(x["residual"])
    for e in x["ids"].unique().tolist():
        slots, rows = torch.where(x["ids"].T == e)
        prefix = f"block_sparse_moe.experts.{e}."
        ref["up"][rows, slots] = torch.cat(
            [
                F.linear(x["norm2"][rows], w[prefix + k + ".weight"])
                for k in ("w1", "w3")
            ],
            -1,
        )
        ref["down"][rows, slots] = F.linear(
            x["act"][rows, slots], w[prefix + "w2.weight"]
        )
        summed.index_add_(
            0,
            rows,
            x["down"][rows, slots] * x["prob"][rows, slots, None].to(summed.dtype),
        )
    ref["out"] = x["residual"] + summed
    return ref


def read_layer(handle, prefix, previous):
    inputs = {
        name[len(prefix) :]: handle.get_tensor(name).cuda()
        for name in handle.keys()  # noqa: SIM118 -- safe_open exposes keys()
        if name.startswith(prefix)
    }
    if "pre" not in inputs:
        inputs["pre"] = handle.get_tensor(previous).cuda()
    return inputs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path, help="hf/ and fleet/ capture directories")
    p.add_argument(
        "--reference-runs",
        required=True,
        type=Path,
        help="baseline ordinary/ and transformers/ runs",
    )
    p.add_argument("--last-layer", type=int, default=21)
    args = p.parse_args()
    cfg = MixtralConfig.from_pretrained(args.checkpoint)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with ExitStack() as stack:
        traces = {}
        for name, backend in (("fleet", "ordinary"), ("hf", "transformers")):
            expected = load_file(args.reference_runs / backend / "logits.safetensors")[
                "prompt1"
            ].float()
            paths = sorted((args.root / name).glob("step*.safetensors"))
            if len(paths) != len(expected):
                raise ValueError("incomplete trace")
            traces[name] = [
                stack.enter_context(safe_open(f, framework="pt")) for f in paths
            ]
            for s, h in enumerate(traces[name]):
                if not torch.equal(h.get_tensor("last_logits"), expected[s]):
                    raise ValueError(
                        f"{name} instrumentation changed step {s + 1} logits"
                    )
        shards = {
            name: stack.enter_context(safe_open(args.checkpoint / name, framework="pt"))
            for name in set(index.values())
        }
        seq_len = sum(h.get_tensor("L00.gate").shape[0] for h in traces["hf"])
        cos, sin = MixtralRotaryEmbedding(cfg, device="cuda")(
            torch.empty(1, device="cuda", dtype=torch.bfloat16),
            torch.arange(seq_len, device="cuda")[None],
        )
        result = {
            "metrics": ["relative_l2", "max_abs", "mismatched_elements"],
            "unchanged_logits": True,
            "layers": [],
        }
        for i in range(args.last_layer + 1):
            prefix = f"model.layers.{i}."
            w = {
                k[len(prefix) :]: shards[v].get_tensor(k).cuda()
                for k, v in index.items()
                if k.startswith(prefix)
            }
            prefix = f"L{i:02d}."
            previous = "embedding" if i == 0 else f"L{i - 1:02d}.out"
            history = {"hf": [], "fleet": []}
            layer = []
            for f, h in zip(traces["fleet"], traces["hf"]):
                x = {
                    k: read_layer(v, prefix, previous)
                    for k, v in (("hf", h), ("fleet", f))
                }
                row = {
                    "propagated": {
                        k: metrics(x["fleet"][k], x["hf"][k]) for k in STAGES
                    },
                    "fleet_ids": x["fleet"]["ids"].tolist(),
                    "hf_ids": x["hf"]["ids"].tolist(),
                }
                for name in ("hf", "fleet"):
                    ref = reference_operators(
                        x[name], w, cfg, history[name], cos[0], sin[0]
                    )
                    row[name + "_same_input"] = {
                        k: metrics(x[name][k], v) for k, v in ref.items() if k != "ids"
                    }
                    row[name + "_same_input_ids"] = ref["ids"].tolist()
                layer.append(row)
            result["layers"].append(layer)
            print("replayed layer", i, flush=True)
        (args.root / "operator_rows.json").write_text(
            json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
