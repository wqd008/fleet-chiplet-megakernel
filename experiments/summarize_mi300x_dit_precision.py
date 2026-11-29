"""Compare matched MI300X DiT runs from their saved outputs and GPU-event samples."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def sample_errors(actual, ref):
    d = (actual.float() - ref.float()).flatten(1).norm(dim=1)
    return (d / ref.float().flatten(1).norm(dim=1).clamp_min(1e-12)).tolist()


def trajectories(actual, ref):
    return [sample_errors(a, b) for a, b in zip(actual, ref, strict=True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root",
        type=Path,
        help="contains b{1,4}-{bf16,fp32} and b{1,4}-control directories",
    )
    args = p.parse_args()
    reports = {}
    for batch in (1, 4):
        runs = {}
        for precision in ("bf16", "fp32"):
            root = args.root / f"b{batch}-{precision}"
            runs[precision] = (
                json.loads((root / "result.json").read_text()),
                load_file(root / "forward.safetensors"),
                load_file(root / "trajectory.safetensors"),
            )
        (bf, fwd, traj), (fp, fwd32, traj32) = runs.values()
        control = load_file(args.root / f"b{batch}-control" / "control.safetensors")
        assert bf["checkpoint_sha256"] == fp["checkpoint_sha256"]
        assert bf["dtype"] == "bfloat16" and fp["dtype"] == "float32"
        assert all(
            torch.equal(fwd[k], fwd32[k]) for k in ("latent", "class_id", "timestep")
        )
        assert all(
            torch.equal(traj[k], traj32[k]) and torch.equal(traj[k], control[k])
            for k in ("initial", "labels")
        )
        assert torch.equal(
            control["default"], traj["official"]
        ), "PyTorch control did not reproduce reference"
        assert len(traj["fleet"]) == len(traj32["fleet"]) == 8
        assert (
            bf["blocks"] == fp["blocks"] == 28 and bf["batch"] == fp["batch"] == batch
        )
        reports[str(batch)] = {
            "bf16_median_ms": bf["median_ms"],
            "fp32_median_ms": fp["median_ms"],
            "speedup": fp["median_ms"] / bf["median_ms"],
            "bf16_ms_range": [min(bf["launch_ms"]), max(bf["launch_ms"])],
            "fp32_ms_range": [min(fp["launch_ms"]), max(fp["launch_ms"])],
            "bf16_images_per_second": 1000 * batch / bf["median_ms"],
            "fp32_images_per_second": 1000 * batch / fp["median_ms"],
            "bf16_forward_epsilon": sample_errors(
                fwd["fleet_output"][:, :4], fwd["official_output"][:, :4]
            ),
            "bf16_forward_variance": sample_errors(
                fwd["fleet_output"][:, 4:], fwd["official_output"][:, 4:]
            ),
            "labels": traj["labels"].tolist(),
            "bf16_fleet_vs_default": trajectories(traj["fleet"], traj["official"]),
            "fp32_fleet_vs_default": trajectories(traj32["fleet"], traj32["official"]),
            "bf16_torch_math_vs_default": trajectories(
                control["math"], control["default"]
            ),
            "bf16_fleet_vs_torch_math": trajectories(traj["fleet"], control["math"]),
        }
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
