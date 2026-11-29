"""Render a complete launch's worker-time distribution and block 13's physical XCD timeline."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    path = parser.parse_args().trace_dir
    with np.load(path / "trace-0-1.npz") as d, np.load(
        path / "trace-nodes.npz"
    ) as nodes:
        keep = np.isin(d["kind"], (186, 187))
        idx = nodes["task_node"][d["task"][keep]]
        layer = nodes["layer"][idx]
        op = nodes["operator"][idx]
        xs, workers = d["xcd"][keep], d["worker"][keep]
        begin, end = d["begin"][keep], d["end"][keep]
        factor = float(d["ns_tick"]) / 1000
        active = layer == 13
        origin = int(begin[active].min())
        # Cast before subtraction since the full trace includes earlier blocks.
        a = (begin.astype(np.int64) - origin) * factor
        b = (end.astype(np.int64) - origin) * factor
    palette = {
        "adaLN_modulation_1": "#89659d",
        "norm": "#9e874b",
        "attn_qkv": "#347faa",
        "attn": "#914a25",
        "attn_proj": "#6daac6",
        "gate": "#8b9da1",
        "mlp_fc1": "#328576",
        "gelu": "#bd8c49",
        "mlp_fc2": "#72ab80",
    }
    labels = [
        "adaLN proj",
        "LayerNorm + mod",
        "QKV",
        "attention",
        "output proj",
        "gated add",
        "MLP fc1",
        "GELU",
        "MLP fc2",
    ]
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(10.5, 6.5), gridspec_kw={"height_ratios": [1.4, 1]}
    )
    lanes = {i: sorted(set(workers[xs == i])) for i in range(8)}
    rects, colors = [], []
    for i in np.flatnonzero(active):
        x, w = int(xs[i]), int(workers[i])
        y = x - 0.45 + 0.9 * lanes[x].index(w) / len(lanes[x])
        hi = y + 0.9 / len(lanes[x])
        rects.append([(a[i], y), (b[i], y), (b[i], hi), (a[i], hi)])
        colors.append(palette[op[i]])
    ax.add_collection(PolyCollection(rects, facecolors=colors, edgecolors="none"))
    ax.set(
        xlim=(0, b[active].max() * 1.01),
        ylim=(7.6, -0.6),
        yticks=range(8),
        ylabel="Physical XCD",
        xlabel="Time from block 13 start (µs)",
        title="DiT-XL/2-256 · block 13 on MI300X · batch 1",
    )
    totals = np.zeros(8)
    for k, color in palette.items():
        mask = (op == k) & (layer >= 0) & (layer < 28)
        vals = np.bincount(xs[mask], weights=(b - a)[mask] / 1000, minlength=8)
        bx.bar(range(8), vals, bottom=totals, color=color)
        totals += vals
    bx.set(
        xlabel="Physical XCD",
        ylabel="Worker time (ms)",
        xticks=range(8),
        title="Accumulated execution time across workers in all 28 blocks",
    )
    for ax in (ax, bx):
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(
        [Patch(facecolor=c) for c in palette.values()],
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(path / "xcd.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
