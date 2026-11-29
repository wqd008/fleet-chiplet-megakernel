"""Plot the same BF16 DiT block in five scheduling configurations on a shared time scale."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    policies = ("plain", "compiled", "qkv", "mlp", "both")
    titles = (
        "Ordinary",
        "Gang compiled, switches off",
        "QKV gang",
        "MLP gang",
        "QKV + MLP gang",
    )
    palette = {
        "attn_qkv": "#005d91",
        "attn": "#a65413",
        "mlp_fc1": "#008575",
        "mlp_fc2": "#68458d",
        "other": "#b7bfc5",
    }
    fig, axes = plt.subplots(len(policies), 1, sharex=True, figsize=(11, 8.7))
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
    fig.suptitle("DiT-XL/2-256 on MI300X  ·  BF16  ·  batch 1  ·  block 13")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(root / "xcd-block13.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
