"""Validate and time eight official CFG sampler steps to the final DiT-512 latent."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from check_mi300x_dit import FleetDiT, ROOT, guided_denoiser
from trace_mi300x_dit_sampling import sampler

BASELINE = ROOT / "docs/results/2026-11-30-MI300X-DiT-XL-2-512"
OFFICIAL_COMMIT = "ed81ce2229091fd4ecc9a223645f95cf379d582b"
STEPS, SEED, CFG = 8, 79, 4.0


def make_denoiser(kind, state, batch, official_model):
    if kind == "official":
        with torch.device("meta"):
            net = official_model(input_size=64)
        net.load_state_dict(state, strict=True, assign=True)
        net = net.to(device="cuda", dtype=torch.bfloat16).eval()
        # Keep the official sinusoidal embedding in FP32 up to its first BF16 linear.
        net.t_embedder.mlp[0].register_forward_pre_hook(lambda _, xs: (xs[0].bfloat16(),))
        return lambda x, t, y: net(x.bfloat16(), t, y)
    gang = kind == "both"
    os.environ["USE_GANG"] = str(int(gang))
    return FleetDiT(state, batch, 28, dtype=torch.bfloat16, gang_qkv=gang, gang_mlp=gang)


def gaussian_draws(initial):
    torch.manual_seed(SEED)
    draws, states = [], []
    for _ in range(STEPS):
        draws.append(torch.randn_like(initial))
        states.append(torch.cuda.get_rng_state())
    return torch.stack(draws), states


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("official", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("batch", type=int, choices=(1, 4))
    p.add_argument("backend", choices=("official", "plain", "both"))
    p.add_argument("--reference", type=Path, help="official trajectory for this batch")
    args = p.parse_args()
    if (args.backend == "official") != (args.reference is None):
        p.error("only Fleet runs require the official trajectory archive")
    official = args.official.resolve()
    rev = subprocess.check_output(["git", "-C", str(official), "rev-parse", "HEAD"], text=True).strip()
    if rev != OFFICIAL_COMMIT:
        raise ValueError(f"unexpected official DiT revision {rev}")
    subprocess.run(["git", "-C", str(official), "diff", "--quiet", "HEAD", "--", "models.py", "diffusion"], check=True)
    sys.path.insert(0, str(official))
    from models import DiT, DiT_XL_2
    from diffusion import create_diffusion

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    batch = args.batch
    archive = BASELINE / f"ref-b{batch}"
    meta = json.loads((archive / "result.json").read_text())
    with args.checkpoint.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if not (meta["passed"] and checksum == meta["checkpoint_sha256"]):
        raise ValueError("incorrect checkpoint or unverified reference input")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    denoise = make_denoiser(args.backend, state, batch, DiT_XL_2)
    del state
    inputs = load_file(archive / "forward.safetensors", device="cuda:0")
    fixed = denoise(inputs["latent"], inputs["timestep"], inputs["class_id"])
    key = "official_output" if args.backend == "official" else "fleet_output"
    if fixed.dtype != torch.bfloat16 or not torch.equal(fixed, inputs[key]):
        raise ValueError("fixed-input denoising no longer matches the 512 baseline")
    images = 1 if batch == 1 else batch // 2
    initial = torch.cat([inputs["latent"][:images]] * 2)
    classes = inputs["class_id"][:images]
    labels = torch.cat([classes, torch.full_like(classes, 1000)])
    diffusion = create_diffusion(str(STEPS))
    guided = guided_denoiser(denoise, batch, DiT.forward_with_cfg)
    kwargs = dict(noise=initial, clip_denoised=False, model_kwargs=dict(y=labels, cfg_scale=CFG),
                  device=initial.device, progress=False)
    noise, rng_states = gaussian_draws(initial)
    torch.manual_seed(SEED)
    free = []
    for step, sample in enumerate(diffusion.p_sample_loop_progressive(guided, initial.shape, **kwargs)):
        if not torch.equal(torch.cuda.get_rng_state(), rng_states[step]):
            raise ValueError(f"unexpected Gaussian draw sequence at step {step+1}")
        free.append(sample["sample"].clone())
    trajectory = torch.stack(free)
    if (trajectory.dtype != torch.float32 or not trajectory.isfinite().all() or len(free) != STEPS):
        raise ValueError("incomplete or non-finite trajectory")

    reference = trajectory
    if args.reference:
        ref = load_file(args.reference, device="cuda:0")
        for name, value in (("initial", initial), ("labels", labels), ("noise", noise)):
            if not torch.equal(ref[name], value):
                raise ValueError(f"{name} differs from the official run")
        reference = ref["trajectory"]

    # Isolate each step: run on the official incoming latent and the identical Gaussian.
    raw_rows, cfg_rows, reset_rows = [], [], []
    raw = []
    def observe(x, t, y):
        v = denoise(x, t, y)
        raw.append(v.clone())
        return v
    observed = guided_denoiser(observe, batch, DiT.forward_with_cfg)
    timesteps = list(reversed(diffusion.timestep_map))
    for i, timestep in enumerate(timesteps):
        z = initial if i == 0 else reference[i-1]
        t = torch.full_like(labels, timestep)
        raw.clear()
        cfg = observed(z, t, y=labels, cfg_scale=CFG)
        next_latent = sampler(diffusion, z, torch.full_like(labels, STEPS-1-i), cfg, noise[i])["sample"]
        if args.backend == "official" and not torch.equal(next_latent, reference[i]):
            raise ValueError(f"same-input replay does not reproduce official step {i+1}")
        raw_rows.append(torch.cat(raw))
        cfg_rows.append(cfg)
        reset_rows.append(next_latent)
    saved = dict(trajectory=trajectory, raw_on_reference=torch.stack(raw_rows),
                 cfg_on_reference=torch.stack(cfg_rows), update_on_reference=torch.stack(reset_rows))
    if args.backend == "official":
        saved.update(initial=initial, labels=labels, noise=noise)
    if not all(t.isfinite().all() for t in saved.values()):
        raise ValueError("non-finite archived diagnostic")
    save_file({k: v.cpu().contiguous() for k,v in saved.items()}, "trajectory.safetensors")

    # Dedicated timing: no hooks for diagnostics, no per-step cloning of sampler states
    # or host readbacks. RNG generation stays inside the official sampling loop.
    wall_ms = []
    warmup_ms = []
    for trial in range(9):
        torch.manual_seed(SEED)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        final = diffusion.p_sample_loop(guided, initial.shape, **kwargs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if not torch.equal(final, trajectory[-1]):
            raise ValueError(f"timed endpoint differs in trial {trial}")
        (warmup_ms if trial < 2 else wall_ms).append(elapsed)
    counts = None
    if args.backend != "official":
        tasks = json.loads(Path("permanent_output_dir/task_graph.json").read_bytes())["all_tasks"]
        counts = dict(total=len(tasks), gang=sum(t["task_type"] == 187 for t in tasks))
        expected = json.loads((BASELINE / "task-counts.json").read_text())[f"b{batch}-{args.backend}"]
        if counts["total"] != expected or counts["gang"] != (28*3*8 if args.backend == "both" else 0):
            raise ValueError(f"unexpected graph: {counts}")
    result = dict(backend=args.backend, batch=batch, conditional_images=images, timesteps=timesteps,
                  input_seed=meta["seed"], noise_seed=SEED, cfg=CFG, class_ids=labels.tolist(),
                  sampler_steps=STEPS, network_calls=STEPS*(2 if batch == 1 else 1),
                  blocks=28, tokens=1024, dtype="bfloat16", sampler_dtype="float32",
                  checkpoint_sha256=checksum, official_commit=rev, task_counts=counts,
                  gpu=torch.cuda.get_device_name(), hip=torch.version.hip, torch=str(torch.__version__),
                  fixed_output_matches_archive=True, timed_endpoints_bitwise_equal=True,
                  warmup_ms=warmup_ms, wall_ms=wall_ms, median_ms=statistics.median(wall_ms))
    Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.backend, batch, result["median_ms"], "ms to final latent", flush=True)


if __name__ == "__main__":
    main()
