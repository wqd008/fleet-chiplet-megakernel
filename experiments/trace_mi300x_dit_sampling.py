"""Replay both sides of an archived BF16 DiT trajectory on the MI300X.

At every step evaluate both denoisers on both prefixes. Check that the original
two trajectories close bitwise before attributing differences to individual stages.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from check_mi300x_dit import FleetDiT


def errors(actual, ref):
    a, r = (v.double().flatten(1) for v in (actual, ref))
    delta = a - r
    norm = delta.norm(dim=1)
    ref_norm = r.norm(dim=1)
    return {
        "relative_l2": (norm / ref_norm.clamp_min(1e-12)).tolist(),
        "delta_l2": norm.tolist(),
        "ref_l2": ref_norm.tolist(),
        "rmse": delta.square().mean(dim=1).sqrt().tolist(),
    }


def guided_from_raw(raw, scale):
    c, u = raw[:, :3].chunk(2)
    eps = u + scale * (c - u)
    return torch.cat((torch.cat((eps, eps)), raw[:, 3:]), dim=1)


def predict(net, x, t, labels, batch, scale, ref):
    recorded = []

    def forward(z, tt, y):
        # Official CFG takes the conditional half of x twice even when the
        # auxiliary half of the sampler state has evolved differently.
        assert torch.equal(z, torch.cat([x[: len(x) // 2]] * 2))
        if batch == 1:
            out = torch.cat(
                [
                    net(a, b, c).clone()
                    for a, b, c in zip(z.split(1), tt.split(1), y.split(1), strict=True)
                ]
            )
        else:
            out = net(z, tt, y).clone()
        recorded.append(out)
        return out

    result = type(ref).forward_with_cfg(
        SimpleNamespace(forward=forward), x, t, labels, scale
    )
    (raw,) = recorded
    assert torch.equal(result, guided_from_raw(raw, scale))
    return raw, result


def sampler(diffusion, z, spaced, output, noise):
    stats = diffusion.p_mean_variance(lambda *_: output, z, spaced, clip_denoised=False)
    std = (0.5 * stats["log_variance"]).exp()
    kick = (spaced != 0).float().view(-1, 1, 1, 1) * std * noise
    return {
        "pred_xstart": stats["pred_xstart"],
        "posterior_mean": stats["mean"],
        "std": std,
        "noise_term": kick,
        "sample": stats["mean"] + kick,
    }


def branch_differences(actual, ref, af, rf, scale):
    ac, au = actual.chunk(2)
    rc, ru = ref.chunk(2)
    n = len(ac)
    return {
        "cond_eps": errors(ac[:, :4], rc[:, :4]),
        "null_eps": errors(au[:, :4], ru[:, :4]),
        "cond_eps3": errors(ac[:, :3], rc[:, :3]),
        "null_eps3": errors(au[:, :3], ru[:, :3]),
        "cond_minus_null3": errors(ac[:, :3] - au[:, :3], rc[:, :3] - ru[:, :3]),
        "cfg_eps3": errors(af[:n, :3], rf[:n, :3]),
        "epsilon4_passthrough": errors(actual[:, 3:4], ref[:, 3:4]),
        "cfg_eps_all4": errors(af[:, :4], rf[:, :4]),
        "learned_variance_channels": errors(actual[:, 4:], ref[:, 4:]),
        "cfg_eps3_with_fp32_combine": errors(
            guided_from_raw(actual.float(), scale)[:n, :3],
            guided_from_raw(ref.float(), scale)[:n, :3],
        ),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--baseline", type=Path, required=True, help="b1-bf16 or b4-bf16 archive"
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--official", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.official.resolve()))
    from models import DiT_XL_2
    from diffusion import create_diffusion

    meta = json.loads((args.baseline / "result.json").read_text())
    assert (
        meta["blocks"] == 28
        and meta["dtype"] == "bfloat16"
        and meta["sampling_steps"] == 8
    )
    with args.checkpoint.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest()
            == meta["checkpoint_sha256"]
        )
    batch, scale = meta["batch"], meta["cfg"]
    traj = load_file(args.baseline / "trajectory.safetensors", device="cuda:0")
    labels, initial = traj["labels"], traj["initial"]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["USE_GANG"] = "0"
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        ref = DiT_XL_2(input_size=32)
    ref.load_state_dict(state, strict=True, assign=True)
    ref = ref.to("cuda", dtype=torch.bfloat16).eval()
    ref.t_embedder.mlp[0].register_forward_pre_hook(lambda _, xs: (xs[0].bfloat16(),))
    fleet = FleetDiT(state, batch, 28, dtype=torch.bfloat16)
    del state
    diffusion = create_diffusion("8")
    torch.manual_seed(meta["sampling_seed"])
    draws = []
    for _ in range(8):
        draws.append((torch.cuda.get_rng_state(), torch.randn_like(initial)))
    rows = []
    archive = {}
    for step, idx in enumerate(reversed(range(8))):
        rz = initial if step == 0 else traj["official"][step - 1]
        fz = initial if step == 0 else traj["fleet"][step - 1]
        spaced = torch.full_like(labels, idx)
        t = torch.full_like(labels, diffusion.timestep_map[idx])
        rng, noise = draws[step]
        row = {
            "step": step + 1,
            "t": int(t[0]),
            "spaced_index": idx,
            "eps_to_pred_xstart_gain": float(
                diffusion.sqrt_recipm1_alphas_cumprod[idx]
            ),
            "eps_to_mean_gain": float(
                diffusion.sqrt_recipm1_alphas_cumprod[idx]
                * diffusion.posterior_mean_coef1[idx]
            ),
            "incoming_latent": errors(fz, rz),
        }
        pairs = {}
        for prefix, z in (("official", rz), ("fleet", fz)):
            raw_r, cfg_r = predict(
                lambda x, tt, y: ref(x.bfloat16(), tt, y),
                z,
                t,
                labels,
                batch,
                scale,
                ref,
            )
            raw_f, cfg_f = predict(fleet, z, t, labels, batch, scale, ref)
            sr = sampler(diffusion, z, spaced, cfg_r, noise)
            sf = sampler(diffusion, z, spaced, cfg_f, noise)
            pairs[prefix] = (sr["sample"], sf["sample"])
            row[prefix + "_prefix"] = {
                **branch_differences(raw_f, raw_r, cfg_f, cfg_r, scale),
                **{k: errors(sf[k], v) for k, v in sr.items()},
            }
            if prefix == "official":
                # Exchange one set of channels at a time; keep the same z and Gaussian draw.
                swaps = {}
                for name, channels in (
                    ("guided_rgb", slice(0, 3)),
                    ("epsilon4", slice(3, 4)),
                    ("variance", slice(4, 8)),
                ):
                    hybrid = cfg_r.clone()
                    hybrid[:, channels] = cfg_f[:, channels]
                    swaps[name] = errors(
                        sampler(diffusion, z, spaced, hybrid, noise)["sample"],
                        sr["sample"],
                    )
                for name, half in (
                    ("cond_rgb", slice(0, len(labels) // 2)),
                    ("null_rgb", slice(len(labels) // 2, None)),
                ):
                    hybrid = raw_r.clone()
                    hybrid[half, :3] = raw_f[half, :3]
                    h = guided_from_raw(hybrid, scale)
                    swaps[name] = errors(
                        sampler(diffusion, z, spaced, h, noise)["sample"], sr["sample"]
                    )
                row["single_substitution"] = swaps
                if step < 2:
                    archive.update(
                        {
                            f"s{step+1}_{k}": v.cpu().contiguous()
                            for k, v in {
                                "z": z,
                                "noise": noise,
                                "torch_raw": raw_r,
                                "fleet_raw": raw_f,
                                "torch_cfg": cfg_r,
                                "fleet_cfg": cfg_f,
                                "torch_pred_xstart": sr["pred_xstart"],
                                "fleet_pred_xstart": sf["pred_xstart"],
                                "torch_mean": sr["posterior_mean"],
                                "fleet_mean": sf["posterior_mean"],
                                "torch_next": sr["sample"],
                                "fleet_next": sf["sample"],
                            }.items()
                        }
                    )
            output, st = (cfg_r, sr) if prefix == "official" else (cfg_f, sf)
            torch.cuda.set_rng_state(rng)
            official_step = diffusion.p_sample(
                lambda *_: output, z, spaced, clip_denoised=False
            )
            assert torch.equal(official_step["sample"], st["sample"]), (
                step,
                prefix,
                "sampler",
            )
            assert torch.equal(st["sample"], traj[prefix][step]), (
                step,
                prefix,
                "archive",
            )
        rr, fr = pairs["official"]
        rf, ff = pairs["fleet"]
        row["free_next"] = errors(ff, rr)
        row["torch_on_fleet_prefix_vs_torch_on_official"] = errors(rf, rr)
        row["fleet_on_fleet_prefix_vs_fleet_on_official"] = errors(ff, fr)
        # Additive decomposition in absolute vector space with a common reference norm.
        a = (fr.double() - rr.double()).flatten(1)
        b = (ff.double() - fr.double()).flatten(1)
        total = (ff.double() - rr.double()).flatten(1)
        nref = rr.double().flatten(1).norm(dim=1)
        row["free_error_decomposition"] = {
            "local_over_ref": (a.norm(dim=1) / nref).tolist(),
            "prefix_over_ref": (b.norm(dim=1) / nref).tolist(),
            "cosine": torch.nn.functional.cosine_similarity(a, b, dim=1).tolist(),
            "closure_max_abs": (total - a - b).abs().max().item(),
        }
        rows.append(row)
    crossing = next(
        (
            r
            for r in rows
            if max(r["free_next"]["relative_l2"]) >= meta["sampler_tolerance"]
        ),
        None,
    )
    result = {
        "batch": batch,
        "labels": labels.tolist(),
        "seed": meta["sampling_seed"],
        "scale": scale,
        "threshold": meta["sampler_tolerance"],
        "first_crossing": crossing["step"] if crossing else None,
        "first_crossing_rows": (
            [
                i
                for i, v in enumerate(crossing["free_next"]["relative_l2"])
                if v >= meta["sampler_tolerance"]
            ]
            if crossing
            else []
        ),
        "eight_steps_bitwise_reproduced": True,
        "steps": rows,
    }
    Path("attribution.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    save_file(archive, "first-two-steps.safetensors")
    print(
        "First crossing",
        result["first_crossing"],
        result["first_crossing_rows"],
        flush=True,
    )


if __name__ == "__main__":
    main()
