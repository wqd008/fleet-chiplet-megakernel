"""Render the executing workers on each physical XCD for one representative MoE layer."""

import argparse
import json
import lzma
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.mixtral_performance.plot_timeline import write_perfetto

COLORS = {
    "shared_w13": "#146868",
    "shared_silu": "#309f91",
    "shared_w2": "#74c4a6",
    "gate": "#88709c",
    "router": "#562d72",
    "w13": "#2c72af",
    "silu": "#66abd2",
    "w2": "#db751c",
    "merge": "#b83451",
}
POLICIES = {
    "plain": "Plain",
    "compiled": "Compiled / off",
    "w13": "W13 only",
    "w2": "W2 only",
    "both": "W13 + W2",
}


def draw(out, traces, step, *, single_row=False):
    policies = (
        {"row1-compiled": "Compiled / off", "row1-both": "W13 + W2"}
        if single_row
        else POLICIES
    )
    height = 5.5 if single_row else 8.5
    fig, axes = plt.subplots(len(policies), 1, figsize=(11, height), sharex=True)
    for ax, (key, label) in zip(axes, policies.items()):
        rows = next(c["workers"] for c in traces[key] if c["step"] == step)
        lanes = {x: sorted({w for w, xx, *_ in rows if xx == x}) for x in range(8)}
        t0 = min(a for _, _, op, _, a, b in rows if op == "shared_w13")
        ends = {
            op: max(b for _, _, s, _, a, b in rows if s == op) - t0 for op in COLORS
        }
        rects, colors = [], []
        for w, x, op, _, a, b in rows:
            if op not in COLORS:
                continue
            n = len(lanes[x])
            y = x - 0.43 + 0.86 * lanes[x].index(w) / n
            top = y + 0.86 / n
            rects.append([(a - t0, y), (b - t0, y), (b - t0, top), (a - t0, top)])
            colors.append(COLORS[op])
        ax.add_collection(PolyCollection(rects, facecolors=colors, edgecolors="none"))
        ax.set_xlim(0, max(axes[0].get_xlim()[1], ends["merge"] * 1.015))
        for stage, style in [("shared_w2", "--"), ("w2", ":")]:
            ax.axvline(ends[stage], color="#1c2531", ls=style, lw=0.9)
        ax.set_ylim(7.6, -0.6)
        ax.set_yticks([0, 2, 4, 6, 7], ["0", "2", "4", "6", "7"])
        ax.set_ylabel(label + "\nXCD", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1].xaxis.set_major_locator(MaxNLocator(10))
    axes[-1].set_xlabel("Time since first shared W13 worker started (µs)")
    name = "Prefill" if step == 1 else "Decode · prediction 8"
    if single_row:
        name += " · one row"
    fig.suptitle(
        f"DeepSeekMoE-16B  |  {name}  |  layer 21, prime prompt",
        x=0.12,
        ha="left",
        fontsize=15,
    )
    fig.legend(
        handles=[
            Patch(facecolor=c, label=k.replace("_", " ")) for k, c in COLORS.items()
        ],
        loc="upper left",
        bbox_to_anchor=(0.115, 1 - 0.476 / height),
        ncol=9,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.12,
        0.028,
        "Each band contains the sampled workers on one physical XCD. Dashed: shared result ready. Dotted: last routed W2 worker finished.",
        fontsize=9,
    )
    fig.subplots_adjust(
        left=0.12,
        right=0.985,
        top=1 - 1.0625 / height,
        bottom=0.8075 / height,
        hspace=0.34,
    )
    prefix = "layer21-row1" if single_row else "layer21"
    fig.savefig(out / f"{prefix}-step{step}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    traces = json.loads(
        lzma.decompress((args.evidence / "layer21-workers.json.xz").read_bytes())
    )
    labels = {
        **POLICIES,
        "row1-compiled": "One row compiled/off",
        "row1-both": "One row W13 + W2",
    }
    write_perfetto(args.evidence / "layer21-decode-perfetto.json.gz", traces, labels)
    for step in (1, 8):
        draw(args.evidence, traces, step)
    draw(args.evidence, traces, 8, single_row=True)
