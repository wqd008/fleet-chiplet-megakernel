"""Compare the ordinary and gang traces including signed-zero bits and expert slots."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, help="root with fleet/ (ordinary) and gang/ captures"
    )
    p.add_argument("--reference-runs", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    refs = {
        name: load_file(args.reference_runs / name / "logits.safetensors")[
            "prompt1"
        ].float()
        for name in ("ordinary", "gang")
    }
    paths = sorted((args.root / "fleet").glob("step*.safetensors"))
    if (
        not paths
        or len(paths) != len(refs["ordinary"])
        or len(paths) != len(refs["gang"])
    ):
        raise ValueError("incomplete ordinary trace or reference")
    steps = []
    for i, path in enumerate(paths):
        with (
            safe_open(path, framework="pt") as a,
            safe_open(args.root / "gang" / path.name, framework="pt") as b,
        ):
            if set(a.keys()) != set(b.keys()):
                raise ValueError("trace keys differ")
            counts = {"tensors": 0, "elements": 0, "differences": {}}
            for key in a.keys():  # noqa: SIM118 -- safe_open exposes keys()
                x, y = a.get_tensor(key), b.get_tensor(key)
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError(f"{key}: incompatible captures")
                counts["tensors"] += 1
                counts["elements"] += x.numel()
                xb, yb = (
                    t.reshape(-1).view(torch.uint8).reshape(t.numel(), t.element_size())
                    for t in (x, y)
                )
                if not torch.equal(xb, yb):
                    counts["differences"][key] = int((xb != yb).any(-1).sum())
            for name, handle in (("ordinary", a), ("gang", b)):
                if not torch.equal(handle.get_tensor("last_logits"), refs[name][i]):
                    raise ValueError(
                        f"{name} step {i + 1}: instrumentation changed logits"
                    )
            steps.append(counts)
    report = {
        "matched_uninstrumented_logits": True,
        "bitwise_equal": all(not s["differences"] for s in steps),
        "steps": steps,
    }
    (args.root / "w2_trace.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["bitwise_equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
