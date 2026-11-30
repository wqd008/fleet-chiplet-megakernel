"""Benchmark one DiT scheduling policy in its own JIT directory."""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from check_mi300x_dit import FleetDiT
from dit_trace import capture_dispatch, capture_forward

POLICIES = ("plain", "compiled", "qkv", "mlp", "both")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="archived b1-bf16 or b4-bf16 directory",
    )
    p.add_argument("--policy", choices=POLICIES, required=True)
    p.add_argument("--alternate", choices=("trajectory", "last-patch"), default="trajectory")
    probes = p.add_mutually_exclusive_group()
    probes.add_argument("--trace", action="store_true")
    probes.add_argument("--dispatch", action="store_true")
    p.add_argument("--probe-trials", type=int, default=1, help="full worker captures")
    p.add_argument("--stage-events", action="store_true", help="observe decoder-block completion counters with dispatch")
    args = p.parse_args()
    if args.probe_trials < 1 or (args.stage_events and not args.dispatch):
        p.error("positive --probe-trials required; --stage-events requires --dispatch")
    meta = json.loads((args.baseline / "result.json").read_text())
    batch = meta["batch"]
    if (
        meta["dtype"] != "bfloat16"
        or meta["blocks"] != 28
        or batch not in (1, 4)
    ):
        p.error("expected a full BF16 baseline at batch 1 or 4")
    with args.checkpoint.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["checkpoint_sha256"]
    if args.alternate == "last-patch" and not meta["passed"]:
        p.error("the forward-only reference must pass the PyTorch checks")
    qkv = args.policy in ("qkv", "both")
    mlp = args.policy in ("mlp", "both")
    os.environ["USE_GANG"] = str(int(args.policy != "plain"))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = FleetDiT(state, batch, 28, dtype=torch.bfloat16, gang_qkv=qkv, gang_mlp=mlp)
    del state
    data = load_file(args.baseline / "forward.safetensors", device="cuda:0")
    z, t, y = (data[k] for k in ("latent", "timestep", "class_id"))
    expected = data["fleet_output"]
    # Alternate inputs exercise conditional/null paths and output-buffer reuse.
    # Save outputs outside timing: cross-policy comparisons use a fresh plain run.
    cases = [("fixed", z, t, y)]
    if args.alternate == "last-patch":
        changed = z.clone()
        changed[:, :, -2:, -2:] += 1.0
        cases.append(("last_patch", changed, t, y))
    else:
        traj = load_file(args.baseline / "trajectory.safetensors", device="cuda:0")
        sampled_z = traj["official"][0]
        half = sampled_z[: len(sampled_z) // 2]
        sample = torch.cat([half, half])
        for idx, (zz, yy) in enumerate(
            zip(sample.split(batch), traj["labels"].split(batch), strict=True)
        ):
            cases.append((f"step2_{idx}", zz, torch.full_like(yy, 856), yy))
    outputs = {}
    for name, xx, tt, yy in cases:
        out = model(xx, tt, yy).clone()
        if name == "fixed" and not torch.equal(out, expected):
            raise ValueError(
                f"{args.policy}: fixed output differs from archived ordinary graph"
            )
        outputs[name] = out.cpu()
    save_file(outputs, "outputs.safetensors")
    model(z, t, y)
    samples = []
    for i in range(9):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        a.record()
        model.mpk()
        b.record()
        b.synchronize()
        if i >= 2:
            samples.append(a.elapsed_time(b))
        if not torch.equal(model.output, expected):
            raise ValueError("timed launch changed output")
    result = {
        "batch": batch,
        "blocks": 28,
        "image_size": z.shape[-1] * 8,
        "tokens": (z.shape[-1] // 2) ** 2,
        "dtype": "bfloat16",
        "policy": args.policy,
        "gang_support": args.policy != "plain",
        "gang_qkv": qkv,
        "gang_mlp": mlp,
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "workers": model.mpk.num_workers,
        "launch_ms": samples,
        "median_ms": statistics.median(samples),
        "archived_output_bitwise_equal": True,
    }
    if args.trace:
        result["trace"] = capture_forward(model, z, t, y, trials=args.probe_trials)
        if not torch.equal(model.output, expected):
            raise ValueError("instrumented output differs")
    if args.dispatch:
        result["dispatch"] = capture_dispatch(model, stages=args.stage_events)
    Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.policy, batch, result["median_ms"], flush=True)


if __name__ == "__main__":
    main()
