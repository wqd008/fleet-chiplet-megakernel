"""Collect the nine FFN checks and directly compare both Fleet W2 implementations."""

import argparse
import json
import lzma
from pathlib import Path

import torch
from check_mi300x_mixtral import compare
from safetensors.torch import load_file, save


def main(root):
    cases = []
    cross = {}
    archive = {}
    for b in (1, 8, 32):
        for l, mode in ((0, "dense"), (1, "ordinary"), (1, "gang")):
            folder = root / f"l{l}-b{b}-{mode}"
            row = json.loads((folder / "metrics.json").read_text())
            if (l, b, mode) != (row["layer"], row["batch"], row["w2"]):
                raise ValueError(f"mislabelled result in {folder}")
            outputs = load_file(str(folder / "outputs.safetensors"))
            archive.update(
                {
                    f"layer{l}.b{b}.{mode}.{name}": value
                    for name, value in outputs.items()
                }
            )
            cases.append(row)
        ordinary, gang = cases[-2:]
        if not all(
            ordinary[key] == gang[key]
            for key in ("token_ids", "input_sha256", "residual_sha256", "routes")
        ):
            raise ValueError(f"inputs or routing differ at batch {b}")
        if any(
            ordinary["hashes"][k]["pytorch"] != v["pytorch"]
            for k, v in gang["hashes"].items()
        ):
            raise ValueError("reference tensors differ across policies")
        metrics = {}
        for key in ("shared", "expert_w2", "routed", "merged", "decoder_output"):
            left = archive[f"layer1.b{b}.ordinary.fleet.{key}"]
            right = archive[f"layer1.b{b}.gang.fleet.{key}"]
            compare(key, right, left, metrics, **ordinary["limits"]["direct"])
            metrics[key].update(
                bitwise_equal=torch.equal(left, right),
                different_elements=int((left != right).sum()),
                elements=left.numel(),
            )
        cross[b] = metrics
    (root / "results.json").write_text(
        json.dumps(
            {"cases": cases, "w2_policy_comparison": cross}, indent=2, allow_nan=False
        )
        + "\n"
    )
    (root / "ffn-outputs.safetensors.xz").write_bytes(lzma.compress(save(archive)))
    print("PASS 3 dense + 6 MoE and cross-policy checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
