"""Validate Fleet against facebookresearch/DiT's FP32 model and spaced diffusion sampler."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo/dit"))
from denoiser import FleetDiT


def difference(actual, expected):
    delta = actual.float() - expected.float()
    return {
        "relative_l2": (delta.norm() / expected.float().norm().clamp_min(1e-12)).item(),
        "max_item_relative_l2": (
            delta.flatten(1).norm(dim=1)
            / expected.float().flatten(1).norm(dim=1).clamp_min(1e-12)
        )
        .max()
        .item(),
        "max_abs": delta.abs().max().item(),
    }


def check_sample(model, fleet, latent, labels, steps):
    from diffusion import create_diffusion

    diffusion = create_diffusion(str(steps))

    def guided(z, t, y, cfg_scale):
        # The official forward_with_cfg duplicates the first half and guides three channels.
        pair = torch.cat([z[: len(z) // 2]] * 2)
        output = fleet(pair, t, y)
        eps, rest = output[:, :3], output[:, 3:]
        cond, uncond = eps.chunk(2)
        return torch.cat(
            [torch.cat([uncond + cfg_scale * (cond - uncond)] * 2), rest], dim=1
        )

    latent = torch.cat([latent[: len(latent) // 2]] * 2)

    def sample(fn):
        torch.manual_seed(79)
        return [
            r["sample"].clone()
            for r in diffusion.p_sample_loop_progressive(
                fn,
                latent.shape,
                noise=latent.clone(),
                clip_denoised=False,
                model_kwargs={"y": labels, "cfg_scale": 4.0},
                device=latent.device,
            )
        ]

    ref = sample(model.forward_with_cfg)
    torch.cuda.synchronize()
    start = time.perf_counter()
    actual = sample(guided)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000
    return [difference(a, b) for a, b in zip(actual, ref, strict=True)], elapsed_ms


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=1)
    parser.add_argument("--layers", type=int, choices=(1, 28), default=28)
    parser.add_argument("--sample-steps", type=int, default=0)
    parser.add_argument(
        "--trace", action="store_true", help="use prepare_trace.py JIT headers, batch 1"
    )
    args = parser.parse_args()
    if args.trace and args.batch != 1:
        parser.error("trace buffer is sized for batch 1")
    if args.sample_steps and (
        args.batch != 4 or args.layers != 28 or args.sample_steps < 2
    ):
        parser.error(
            "sampling requires the complete batch-4 graph and at least two timesteps"
        )
    sys.path.insert(0, str(args.official.resolve()))
    from models import DiT_XL_2

    # Baseline acceptance fixed before measurement; official checkpoint is FP32.
    tolerance = 1e-4
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["USE_GANG"] = "0"
    torch.manual_seed(314)
    with args.checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        ref = DiT_XL_2(input_size=32)
    ref.load_state_dict(state, strict=True, assign=True)
    ref = ref.to("cuda").eval()
    print("Building graph", args.batch, args.layers, flush=True)
    fleet = FleetDiT(state, args.batch, args.layers, inspect=True)
    x = torch.randn(args.batch, 4, 32, 32, device="cuda")
    t = torch.tensor([724, 415, 103, 999][: args.batch], device="cuda")
    y = torch.tensor([207, 360, 1000, 1000][: args.batch], device="cuda")
    captures = {}
    handles = []

    def hook(key):
        def capture(mod, inputs, out):
            captures[key] = out.detach()

        return capture

    for i in (0, 13, 27):
        handles.append(ref.blocks[i].register_forward_hook(hook(f"block{i}")))

    # Input of the output projection is attention's concatenated value vectors.
    def attention_input(mod, inputs):
        captures["attention0"] = inputs[0].detach()

    handles.append(ref.blocks[0].attn.proj.register_forward_pre_hook(attention_input))

    def compare(latent, archive=False):
        output = ref(latent, t, y)
        actual = fleet(latent, t, y)
        torch.cuda.synchronize()
        checks = {k: difference(v, captures[k]) for k, v in fleet.observed.items()}
        if args.layers == 28:
            if archive:
                save_file(
                    {
                        "latent": latent.cpu(),
                        "timestep": t.cpu(),
                        "class_id": y.cpu(),
                        "fleet_output": actual.cpu(),
                        "official_output": output.contiguous().cpu(),
                    },
                    "forward.safetensors",
                )
            checks["epsilon"] = difference(actual[:, :4], output[:, :4])
            checks["variance"] = difference(actual[:, 4:], output[:, 4:])
        return checks

    checks = compare(x, archive=True)
    first = fleet.observed["attention0"][:, 0].clone()
    ref_first = captures["attention0"][:, 0].clone()
    changed = x.clone()
    changed[:, :, -2:, -2:] += 1.0
    perturb = compare(changed)
    d = fleet.observed["attention0"][:, 0] - first
    dr = captures["attention0"][:, 0] - ref_first
    effect = difference(d, dr)
    for h in handles:
        h.remove()
    fleet(x, t, y)
    samples = []
    for trial in range(9):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        a.record()
        fleet.mpk()
        b.record()
        b.synchronize()
        if trial >= 2:
            samples.append(a.elapsed_time(b))
    trajectory, sampler_ms = (
        check_sample(ref, fleet, x, y, args.sample_steps)
        if args.sample_steps
        else ([], None)
    )
    passed = (
        all(
            v["max_item_relative_l2"] < tolerance
            for v in [*checks.values(), *perturb.values()]
        )
        and dr.norm().item() > 0
        and effect["relative_l2"] < 0.01
        and all(v["max_item_relative_l2"] < 0.001 for v in trajectory)
    )
    result = {
        "batch": args.batch,
        "blocks": args.layers,
        "dtype": "float32",
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "checkpoint_sha256": checksum,
        "t": t.tolist(),
        "y": y.tolist(),
        "seed": 314,
        "checks": checks,
        "changed_last_patch": perturb,
        "first_query_delta": effect,
        "first_query_delta_norm": d.norm().item(),
        "reference_delta_norm": dr.norm().item(),
        "tolerance": tolerance,
        "launch_ms": samples,
        "median_ms": statistics.median(samples),
        "sampling_steps": len(trajectory),
        "sampling_seed": 79,
        "cfg": 4.0,
        "sampler_wall_ms": sampler_ms,
        "sampling_trajectory": trajectory,
        "passed": passed,
    }
    if args.trace:
        from dit_trace import capture_forward

        result["trace"] = capture_forward(fleet, x, t, y)
    Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("RESULT", result, flush=True)
    if not passed:
        raise SystemExit("DiT comparison exceeded tolerance")


if __name__ == "__main__":
    main()
