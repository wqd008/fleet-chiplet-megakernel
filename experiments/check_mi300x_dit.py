"""Validate Fleet against facebookresearch/DiT's model and spaced diffusion sampler."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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


def guided_denoiser(denoise, batch, forward_with_cfg):
    """Apply official CFG at the requested physical network batch."""
    def forward(z, t, y):
        if batch == 1:
            return torch.cat(
                [
                    denoise(zz, tt, yy).clone()
                    for zz, tt, yy in zip(
                        z.split(1), t.split(1), y.split(1), strict=True
                    )
                ]
            )
        return denoise(z, t, y)

    adapter = SimpleNamespace(forward=forward)
    return lambda z, t, **kw: forward_with_cfg(adapter, z, t, **kw)


def check_sample(
    model,
    fleet,
    latent,
    labels,
    steps,
    *,
    archive="trajectory.safetensors",
    candidate_key="fleet",
    reference_key="official",
):
    from diffusion import create_diffusion

    diffusion = create_diffusion(str(steps))

    batch = fleet.batch
    if batch == 1:
        labels = torch.cat([labels, torch.full_like(labels, 1000)])
    latent = torch.cat([latent[: len(labels) // 2]] * 2)

    # Run the original three-channel CFG formula in both paths. With a physical
    # batch of one, a conditional and an unconditional launch serve each step.
    ref_guided = guided_denoiser(lambda z, t, y: model(z.to(fleet.dtype), t, y),
                                 batch, type(model).forward_with_cfg)
    fleet_guided = guided_denoiser(fleet, batch, type(model).forward_with_cfg)
    inputs = []

    def record(z, t, **kwargs):
        inputs.append((z.clone(), t.clone()))
        return ref_guided(z, t, **kwargs)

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

    ref = sample(record)
    torch.cuda.synchronize()
    start = time.perf_counter()
    actual = sample(fleet_guided)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000
    same_input = []
    for z, t in inputs:
        a = fleet_guided(z, t, y=labels, cfg_scale=4.0)
        b = ref_guided(z, t, y=labels, cfg_scale=4.0)
        same_input.append(
            {
                "t": int(t[0]),
                "epsilon": difference(a[:, :4], b[:, :4]),
                "variance": difference(a[:, 4:], b[:, 4:]),
            }
        )
    save_file(
        {
            "initial": latent.cpu(),
            "labels": labels.cpu(),
            candidate_key: torch.stack(actual).cpu(),
            reference_key: torch.stack(ref).cpu(),
        },
        archive,
    )
    return (
        [difference(a, b) for a, b in zip(actual, ref, strict=True)],
        elapsed_ms,
        same_input,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=1)
    parser.add_argument("--image-size", type=int, choices=(256, 512), default=256)
    parser.add_argument("--layers", type=int, choices=(1, 28), default=28)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--sample-steps", type=int, default=0)
    parser.add_argument(
        "--trace", action="store_true", help="use prepare_trace.py JIT headers, batch 1"
    )
    args = parser.parse_args()
    if args.trace and args.batch != 1:
        parser.error("trace buffer is sized for batch 1")
    if args.sample_steps and (args.layers != 28 or args.sample_steps < 2):
        parser.error("sampling requires the complete graph and at least two timesteps")
    sys.path.insert(0, str(args.official.resolve()))
    from models import DiT_XL_2

    # Baseline acceptance fixed before measurement; official checkpoint is FP32.
    dtype = getattr(torch, args.dtype)
    bf16 = dtype == torch.bfloat16
    tolerance = 0.05 if bf16 else 1e-4
    sampler_tolerance = 0.05 if bf16 else 0.001
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["USE_GANG"] = "0"
    torch.manual_seed(314)
    with args.checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    side = args.image_size // 8
    if tuple(state["pos_embed"].shape) != (1, (side // 2) ** 2, 1152):
        parser.error("checkpoint position embeddings do not match --image-size")
    with torch.device("meta"):
        ref = DiT_XL_2(input_size=side)
    ref.load_state_dict(state, strict=True, assign=True)
    ref = ref.to(device="cuda", dtype=dtype).eval()
    if bf16:
        # The official sinusoid uses FP32 even for low precision models.
        ref.t_embedder.mlp[0].register_forward_pre_hook(
            lambda mod, inputs: (inputs[0].to(dtype),)
        )
    print("Building graph", args.batch, args.layers, flush=True)
    fleet = FleetDiT(state, args.batch, args.layers, inspect=True, dtype=dtype)
    x = torch.randn(args.batch, 4, side, side, device="cuda")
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
        output = ref(latent.to(dtype), t, y)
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
    d = fleet.observed["attention0"][:, 0].float() - first.float()
    dr = captures["attention0"][:, 0].float() - ref_first.float()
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
    trajectory, sampler_ms, same_input = (
        check_sample(ref, fleet, x, y, args.sample_steps)
        if args.sample_steps
        else ([], None, [])
    )
    passed = (
        all(
            v["max_item_relative_l2"] < tolerance
            for v in [*checks.values(), *perturb.values()]
        )
        and dr.norm().item() > 0
        and (d.float().norm().item() > 0 if bf16 else effect["relative_l2"] < 0.01)
        and all(v["max_item_relative_l2"] < sampler_tolerance for v in trajectory)
    )
    result = {
        "batch": args.batch,
        "image_size": args.image_size,
        "tokens": (side // 2) ** 2,
        "blocks": args.layers,
        "dtype": args.dtype,
        "sampler_tolerance": sampler_tolerance,
        "sampler_same_input": same_input,
        "sampler_network_calls_per_step": 2 if args.batch == 1 else 1,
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
