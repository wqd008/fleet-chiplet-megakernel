"""Plot the same BF16 DiT block in five scheduling configurations on a shared time scale."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np


def plot_completion_changes(root):
    data = json.loads((root / "attribution.json").read_text())
    names = {
        "scan_start_to_embedding": "Scan start to embedding complete",
        "norm1": "Condition and first norm",
        "attn_qkv": "QKV",
        "attn": "QKV complete to attention complete",
        "norm2": "Output projection, residual and norm",
        "mlp_fc1": "MLP fc1",
        "gelu": "GELU",
        "mlp_fc2": "MLP fc2",
        "block_end": "Final block residual",
        "outer_launch_and_model_tail": "Outer launch and model tail",
    }
    fig, ax = plt.subplots(figsize=(10, 5.8))
    y = np.arange(len(names))
    for left, right, offset, color, label in (
        ("plain", "compiled", -0.19, "#387ba3", "Compile gang support"),
        ("compiled", "both", 0.19, "#b56a37", "Enable QKV + MLP"),
    ):
        a, b = (data[k]["scheduler"]["mean_stage_ms"] for k in (left, right))
        change = [b[k] - a[k] for k in names]
        ax.barh(y + offset, change, 0.36, color=color, label=label)
    ax.axvline(0, color="#374957", linewidth=0.8)
    ax.set(yticks=y, yticklabels=list(names.values()),
           xlabel="Change in elapsed time across all 28 blocks (ms)")
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("DiT-XL/2-512, batch 4: scheduler-observed completion intervals", loc="left")
    fig.tight_layout()
    fig.savefig(root / "completion-deltas.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--batch4-512", action="store_true", help="three B4 policies and a zoomable block trace")
    args = p.parse_args()
    root = args.root
    policies = ("plain", "compiled", "qkv", "mlp", "both")
    titles = (
        "Ordinary",
        "Gang compiled, switches off",
        "QKV gang",
        "MLP gang",
        "QKV + MLP gang",
    )
    if args.batch4_512:
        policies = ("plain", "compiled", "both")
        titles = (titles[0], titles[1], titles[-1])
    palette = {
        "attn_qkv": "#005d91",
        "attn": "#a65413",
        "mlp_fc1": "#008575",
        "mlp_fc2": "#68458d",
        "other": "#b7bfc5",
    }
    fig, axes = plt.subplots(len(policies), 1, sharex=True, figsize=(11, 8.7))
    events = []
    max_time = 0
    for ax, policy, title in zip(axes, policies, titles, strict=True):
        folder = root / f"trace-{policy}"
        with np.load(folder / "trace-0-1.npz") as tr, np.load(
            folder / "trace-nodes.npz"
        ) as nodes:
            compute = np.isin(tr["kind"], (186, 187))
            idx = nodes["task_node"][tr["task"][compute]]
            block = nodes["layer"][idx] == 13
            op = nodes["operator"][idx][block]
            xs = tr["xcd"][compute]
            workers = tr["worker"][compute]
            lanes = {
                i: {w: j for j, w in enumerate(np.unique(workers[xs == i]))}
                for i in range(8)
            }
            start = tr["begin"][compute][block]
            origin = start.min()
            factor = float(tr["ns_tick"]) / 1000
            a = (start - origin) * factor
            b = (tr["end"][compute][block] - origin) * factor
            xs, workers = xs[block], workers[block]
        if args.batch4_512:
            # Perfetto displays each physical XCD with a separate lane for every worker.
            for x in range(8):
                pid = policies.index(policy) * 8 + x + 1
                events.append(dict(ph="M", name="process_name", pid=pid, tid=0,
                                   args=dict(name=f"{policy} / XCD {x}")))
            for x, w, t0, t1, kind in zip(xs, workers, a, b, op, strict=True):
                events.append(dict(ph="X", pid=policies.index(policy) * 8 + int(x) + 1,
                                   tid=int(w), ts=round(t0, 3), dur=round(t1-t0, 3),
                                   name=str(kind), cat="worker"))
        polygons = []
        colors = []
        for x, w, t0, t1, k in zip(xs, workers, a, b, op, strict=True):
            lo = x - 0.44 + 0.88 * lanes[x][w] / len(lanes[x])
            hi = lo + 0.88 / len(lanes[x])
            polygons.append(((t0, lo), (t1, lo), (t1, hi), (t0, hi)))
            colors.append(palette.get(k, palette["other"]))
        ax.add_collection(
            PolyCollection(polygons, facecolors=colors, edgecolors="none")
        )
        ax.set(ylim=(7.55, -0.55), yticks=[0, 2, 4, 6, 7], ylabel="XCD")
        ax.set_title(f"{title}   ·   {b.max():,.0f} µs", loc="left", fontsize=10)
        ax.spines[["right", "top"]].set_visible(False)
        max_time = max(max_time, b.max())
    axes[-1].set(
        xlim=(0, max_time * 1.01),
        xlabel="Time from the first observed worker in block 13 (µs)",
    )
    fig.legend(
        [Patch(color=c) for c in palette.values()],
        ["QKV", "Attention", "MLP fc1", "MLP fc2", "Other"],
        loc="lower center",
        ncol=5,
        frameon=False,
    )
    resolution, batch = (512, 4) if args.batch4_512 else (256, 1)
    title = f"DiT-XL/2-{resolution} on MI300X  ·  BF16  ·  batch {batch}  ·  block 13"
    fig.suptitle(title + ("  ·  worker-instrumented" if args.batch4_512 else ""))
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(root / "xcd-block13.png", dpi=170)
    plt.close(fig)
    if events:
        plot_completion_changes(root)
        with gzip.open(root / "block13-perfetto.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
