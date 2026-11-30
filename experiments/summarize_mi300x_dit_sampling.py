"""Collect DiT-512 sampler measurements and archive the tensors used for comparisons."""
import argparse
import hashlib
import json
import lzma
import shutil
import statistics
from pathlib import Path

import torch
from safetensors.torch import load_file, save

BASELINE = Path(__file__).resolve().parents[1] / "docs/results/2026-11-30-MI300X-DiT-XL-2-512"
BACKENDS = ("official", "plain", "both")
FIELDS = ("trajectory", "raw_on_reference", "cfg_on_reference", "update_on_reference")
THRESHOLD = 0.05


def errors(actual, reference):
    """Relative L2 separately for every (step, sampler row), with an FP64 reduction."""
    a, b = actual.double().flatten(2), reference.double().flatten(2)
    return ((a - b).norm(dim=2) / b.norm(dim=2).clamp_min(1e-12)).tolist()


def compare(actual, ref, n):
    free = errors(actual["trajectory"], ref["trajectory"])
    raw, raw_ref = actual["raw_on_reference"], ref["raw_on_reference"]
    cfg, cfg_ref = actual["cfg_on_reference"], ref["cfg_on_reference"]
    cond = [row[:n] for row in free]
    aux = [row[n:] for row in free]

    def first_failure(rows):
        return [next((i for i, row in enumerate(rows, 1) if row[j] > THRESHOLD), None)
                for j in range(n)]

    return dict(
        free_conditional=cond, free_auxiliary=aux,
        first_over_5pct_conditional=first_failure(cond),
        first_over_5pct_auxiliary=first_failure(aux),
        fixed_conditional_epsilon=errors(raw[:, :n, :4], raw_ref[:, :n, :4]),
        fixed_unconditional_epsilon=errors(raw[:, n:, :4], raw_ref[:, n:, :4]),
        fixed_guided_three_channels=errors(cfg[:, :n, :3], cfg_ref[:, :n, :3]),
        fixed_fourth_epsilon_channel=errors(raw[:, :, 3:4], raw_ref[:, :, 3:4]),
        fixed_learned_variance=errors(raw[:, :, 4:], raw_ref[:, :, 4:]),
        fixed_guided_update=errors(actual["update_on_reference"], ref["trajectory"]),
    )


def collect(root, dest, batch):
    info, tensors = {}, {}
    n = 1 if batch == 1 else batch // 2
    for backend in BACKENDS:
        folder = root / f"b{batch}-{backend}"
        data = json.loads((folder / "result.json").read_text())
        expected = dict(backend=backend, batch=batch, blocks=28, tokens=1024,
                        dtype="bfloat16", sampler_dtype="float32", conditional_images=n,
                        timesteps=[999, 856, 714, 571, 428, 285, 143, 0], cfg=4.0,
                        sampler_steps=8, network_calls=16 if batch == 1 else 8,
                        class_ids=([207] if n == 1 else [207, 360]) + [1000] * n,
                        input_seed=314, noise_seed=79, fixed_output_matches_archive=True,
                        timed_endpoints_bitwise_equal=True)
        if any(data[k] != v for k, v in expected.items()):
            raise ValueError(f"unexpected run metadata in {folder}")
        if len(data["wall_ms"]) != 7 or len(data["warmup_ms"]) != 2:
            raise ValueError(f"incomplete timing samples in {folder}")
        times = data["wall_ms"]
        median = statistics.median(times)
        if median != data["median_ms"] or not all(0 < v < float("inf") for v in times):
            raise ValueError(f"invalid latency data in {folder}")
        tel = dict(median_ms=median, range_ms=[min(times), max(times)],
                   conditional_latents_per_s=1000 * n / median)
        if backend != "official":
            forward = json.loads((BASELINE / folder.name / "result.json").read_text())
            tel["prior_single_forward_median_ms"] = forward["median_ms"]
        info[backend] = tel
        saved = load_file(folder / "trajectory.safetensors")
        for field in FIELDS:
            is_pred = field in ("raw_on_reference", "cfg_on_reference")
            expected_shape = (8, 2*n, 8 if is_pred else 4, 64, 64)
            if (saved[field].shape != expected_shape or not saved[field].isfinite().all()
                    or saved[field].dtype != (torch.bfloat16 if is_pred else torch.float32)):
                raise ValueError(f"invalid {folder.name}/{field}")
        tensors[backend] = saved
        (dest / folder.name).mkdir(exist_ok=True)
        shutil.copyfile(folder / "result.json", dest / folder.name / "result.json")

    official = tensors["official"]
    if not torch.equal(official["trajectory"], official["update_on_reference"]):
        raise ValueError("official fixed-input replay diverged")
    comparisons = {name: compare(tensors[name], official, n) for name in ("plain", "both")}
    equal = {f: [torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                 for a, b in zip(tensors["plain"][f], tensors["both"][f], strict=True)]
             for f in FIELDS}

    # Preserve every field of all three original runs. Alias only identical bytes,
    # and keep hashes and a name map so each original measurement can be recovered.
    unique, aliases, digest_map = {}, {}, {}
    for backend in BACKENDS:
        aliases[backend] = {}
        for field, tensor in sorted(tensors[backend].items()):
            digest = hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            key = (digest, tensor.dtype, tuple(tensor.shape))
            if key not in digest_map:
                name = f"{backend}.{field}"
                unique[name] = tensor
                digest_map[key] = name
            aliases[backend][field] = dict(key=digest_map[key], sha256=digest)
    archive = dest / f"b{batch}-trajectories.safetensors.xz"
    with lzma.open(archive, "wb", preset=3) as out:
        out.write(save(unique))
    return dict(latency=info, per_image_relative_l2=comparisons,
                both_vs_plain_bitwise_equal_by_step=equal,
                both_vs_plain_wall_change_pct=100*(info["both"]["median_ms"]/info["plain"]["median_ms"]-1),
                archived_tensors=aliases, archive=archive.name)


def plot_trajectories(by_batch, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = (("b1", 0, "B1 / class 207", "#0072B2", "o"),
              ("b4", 0, "B4 / class 207", "#D55E00", "s"),
              ("b4", 1, "B4 / class 360", "#009E73", "^"))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), constrained_layout=True)
    for ax, field, title in zip(axes, ("free_conditional", "fixed_guided_update"),
                               ("Independent eight-step trajectories", "Each step starts at the PyTorch latent")):
        for batch, idx, label, color, marker in series:
            vals = by_batch[batch]["per_image_relative_l2"]["plain"][field]
            ax.plot(range(1, 9), [100 * step[idx] for step in vals], color=color,
                    linestyle="-", marker=marker, markersize=4, linewidth=1.6, label=label)
        ax.axhline(100 * THRESHOLD, color="#545454", ls="--", linewidth=1, label="5% threshold")
        ax.set(title=title, xlabel="Sampler update", xticks=range(1, 9), ylim=(0, None))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Conditional latent relative L2 (%)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.savefig(dest / "trajectory-errors.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    args = p.parse_args()
    dest = args.runs / "evidence"
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    by_batch = {f"b{b}": collect(args.runs, dest, b) for b in (1, 4)}
    plot_trajectories(by_batch, dest)
    (dest / "summary.json").write_text(json.dumps(dict(relative_l2_threshold=THRESHOLD,
        by_batch=by_batch), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
