"""FP64 dot-product witnesses and Q/K/V substitutions for the first amplifying attention."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from replay import attention
from safetensors import safe_open
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    root = args.root
    cfg = MixtralConfig.from_pretrained(args.checkpoint)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with ExitStack() as stack:
        files = {
            name: [
                stack.enter_context(safe_open(path, framework="pt"))
                for path in sorted((root / name).glob("step*.safetensors"))
            ]
            for name in ("hf", "fleet")
        }

        def get(name, s, key):
            return files[name][s].get_tensor(key)

        def weight(key):
            with safe_open(args.checkpoint / index[key], framework="pt") as handle:
                return handle.get_tensor(key)

        def witness(row, channel, x, w, a, b, projection):
            # BF16 operands have exact binary64 products; summation residual is far
            # below one BF16 spacing at the reported coordinates.
            exact = torch.dot(x.double().cpu(), w.double().cpu()).item()
            av, bv = float(a), float(b)
            midpoint = (av + bv) * 0.5
            da, db = abs(exact - av), abs(exact - bv)
            # torch's double -> BF16 cast can pass through FP32. Compare the
            # adjoining BF16 numbers directly to avoid a second rounding at a tie.
            nearest = (
                av
                if da < db or (da == db and (int(a.view(torch.int16)) & 1) == 0)
                else bv
            )
            return {
                "row": row,
                "packed_channel": channel,
                "projection": projection,
                "fleet": av,
                "hf": bv,
                "fp64": exact,
                "nearest_bf16": nearest,
                "via_fp32": torch.tensor(exact, dtype=torch.float32)
                .to(torch.bfloat16)
                .item(),
                "midpoint": midpoint,
                "distance_to_midpoint_in_output_gap": abs(exact - midpoint)
                / abs(av - bv),
                "adjacent_bf16": bool(torch.nextafter(a.cpu(), b.cpu()) == b.cpu()),
            }

        reports = {}
        qkv_witnesses = []
        for s in (0, 7):
            xf, xh = [get(n, s, "L00.norm1") for n in ("fleet", "hf")]
            assert torch.equal(xf, xh)
            f, h = [get(n, s, "L00.qkv") for n in ("fleet", "hf")]
            for row, channel in (f != h).nonzero().tolist():
                group, lane = divmod(channel, 6 * 128)
                if lane < 4 * 128:
                    op, col = "q", group * 4 * 128 + lane
                else:
                    op, col = ("k" if lane < 5 * 128 else "v"), group * 128 + lane % 128
                w = weight(f"model.layers.0.self_attn.{op}_proj.weight")
                item = witness(
                    row, channel, xf[row], w[col], f[row, channel], h[row, channel], op
                )
                qkv_witnesses.append(dict(step=s + 1, **item))
        reports["first_qkv_differences"] = qkv_witnesses
        # Check the separate, reproducible SiLU discrepancy at the actual inputs.
        activations = []
        for s in (0, 7):
            gu = get("fleet", s, "L18.up")
            g, u = gu.chunk(2, -1)
            native = torch.nn.functional.silu(g.cuda()).cpu() * u
            actual = get("fleet", s, "L18.act")
            for row, slot, col in (native != actual).nonzero().tolist():
                x, y = g[row, slot, col], u[row, slot, col]
                exact = (x.double() / (1 + (-x.double()).exp())).item()
                activations.append(
                    {
                        "step": s + 1,
                        "row": row,
                        "slot": slot,
                        "channel": col,
                        "gate": float(x),
                        "up": float(y),
                        "silu_fp64": exact,
                        "silu_bf16": torch.tensor(exact, dtype=torch.float64)
                        .to(x.dtype)
                        .item(),
                        "fleet": float(actual[row, slot, col]),
                        "hf": float(native[row, slot, col]),
                    }
                )
        reports["silu"] = activations
        qkv = {
            n: torch.cat([h.get_tensor("L02.qkv") for h in fs]).to("cuda")
            for n, fs in files.items()
        }
        n = len(qkv["hf"])
        cos, sin = MixtralRotaryEmbedding(cfg, device="cuda")(
            torch.empty(1, device="cuda", dtype=torch.bfloat16),
            torch.arange(n, device="cuda")[None],
        )
        ends = [h.get_tensor("L02.qkv").shape[0] for h in files["hf"]]
        expected = get("hf", 7, "L02.attn").cuda()
        observed = get("fleet", 7, "L02.attn").cuda()

        def run(mixed, capture=None):
            history = []
            for step, chunk in enumerate(mixed.split(ends), start=1):
                out = attention(
                    cfg,
                    chunk,
                    history,
                    cos[0],
                    sin[0],
                    capture=capture if step == len(ends) else None,
                )
            return {
                "vs_hf_relative_l2": (
                    (out.float() - expected).norm() / expected.float().norm()
                ).item(),
                "vs_fleet_relative_l2": (
                    (out.float() - observed).norm() / observed.float().norm()
                ).item(),
            }

        hybrids = {}
        for key, sl, rows in [
            ("all", slice(None), slice(None)),
            ("current_q", slice(0, 4), slice(-1, None)),
            ("all_k", slice(4, 5), slice(None)),
            ("all_v", slice(5, 6), slice(None)),
            ("past_kv", slice(4, 6), slice(0, -1)),
            ("current_qkv", slice(None), slice(-1, None)),
        ]:
            mixed = qkv["hf"].clone().view(n, 8, 6, 128)
            mixed[rows, :, sl] = qkv["fleet"].view_as(mixed)[rows, :, sl]
            hybrids[key] = run(mixed.view(n, -1))
        hybrids["hf_control"] = run(qkv["hf"])
        assert (
            hybrids["all"]["vs_fleet_relative_l2"] == 0
            and hybrids["hf_control"]["vs_hf_relative_l2"] == 0
        )
        reports["layer2_step8_attention"] = hybrids
        boundaries = {"fleet": {}, "hf": {}}
        for name, capture in boundaries.items():
            run(qkv[name], capture)
        attention_stages = {}
        for key, reference in boundaries["hf"].items():
            reference = reference.float()
            delta = boundaries["fleet"][key].float() - reference
            attention_stages[key] = {
                "relative_l2": (delta.norm() / reference.norm()).item(),
                "max_abs": delta.abs().amax().item(),
            }
        reports["layer2_step8_attention_stages"] = attention_stages
        gates = {}
        for name in files:
            logits = get(name, 7, "L21.gate")[0].float()
            ranked = logits.argsort(descending=True, stable=True)
            gates[name] = {
                "logits": logits.tolist(),
                "selected": get(name, 7, "L21.ids")[0].tolist(),
                "second_minus_third": (logits[ranked[1]] - logits[ranked[2]]).item(),
                "expert0_minus_expert4": (logits[0] - logits[4]).item(),
            }
        reports["layer21_step8_gate"] = gates
        per_pos = []
        for row in range(n):
            mixed = qkv["hf"].clone()
            mixed[row] = qkv["fleet"][row]
            per_pos.append(run(mixed))
        reports["one_position_at_a_time"] = per_pos
    (root / "witnesses.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
