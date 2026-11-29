"""Replay the FP32 reduction tree of the 256-thread, width-4096 Mixtral RMSNorm."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import MixtralConfig


def fleet_sum(row):
    # Each thread reads 8 adjacent values per iteration; four 64-lane waves
    # reduce the per-thread sums, then the four wave leaders reduce together.
    values = row.float().reshape(-1, 256, 8)
    sums = torch.zeros(256, device=row.device)
    for tile in values.unbind():
        for x in tile.unbind(dim=1):
            sums = sums + x * x
    lanes = torch.arange(64, device=row.device)
    waves = sums.reshape(4, 64)
    for offset in (32, 16, 8, 4, 2, 1):
        waves = waves + waves[:, lanes ^ offset]
    sums = waves[:, 0]
    lanes = torch.arange(4, device=row.device)
    for offset in (2, 1):
        sums = sums + sums[lanes ^ offset]
    return sums[0]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    cfg = MixtralConfig.from_pretrained(args.checkpoint)
    if cfg.hidden_size != 4096:
        raise ValueError("this reduction witness is for width 4096")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    layers = json.loads((args.root / "operator_rows.json").read_text())["layers"]
    results = []
    for layer in range(22, len(layers)):
        for step, s in enumerate(layers[layer], start=1):
            for op, key, wkey in (
                ("norm1", f"L{layer - 1:02d}.out", "input_layernorm"),
                ("norm2", f"L{layer:02d}.residual", "post_attention_layernorm"),
            ):
                for row, (_, _, count) in enumerate(s["fleet_same_input"][op]):
                    if not count:
                        continue
                    with safe_open(
                        args.root / "fleet" / f"step{step:02d}.safetensors",
                        framework="pt",
                    ) as h:
                        batch = h.get_tensor(key).cuda()
                        actual = h.get_tensor(f"L{layer:02d}.{op}")[row].cuda()
                    wk = f"model.layers.{layer}.{wkey}.weight"
                    with safe_open(args.checkpoint / index[wk], framework="pt") as h:
                        w = h.get_tensor(wk).cuda()
                    x = batch[row]
                    fleet_mean = fleet_sum(x) / cfg.hidden_size
                    native_mean = batch.float().square().mean(-1)[row]
                    exact_mean = x.double().square().mean()
                    scales = [
                        torch.rsqrt(m + cfg.rms_norm_eps)
                        for m in (fleet_mean, native_mean, exact_mean)
                    ]
                    outs = [(x.float() * k).to(x.dtype) * w for k in scales[:2]]
                    if not torch.equal(outs[0], actual) or int(
                        (outs[1] != actual).sum()
                    ) != int(count):
                        raise ValueError(
                            f"reduction witness failed at layer {layer} row {row}"
                        )
                    results.append(
                        {
                            "layer": layer,
                            "op": op,
                            "step": step,
                            "row": row,
                            "mean_square": dict(
                                zip(
                                    ("fleet_tree", "torch", "fp64"),
                                    [
                                        m.item()
                                        for m in (fleet_mean, native_mean, exact_mean)
                                    ],
                                )
                            ),
                            "rsqrt": dict(
                                zip(
                                    ("fleet_tree", "torch", "fp64"),
                                    [m.item() for m in scales],
                                )
                            ),
                            "tree_output_mismatches": int((outs[0] != actual).sum()),
                            "torch_output_mismatches": int(count),
                        }
                    )
    (args.root / "norm_witnesses.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
