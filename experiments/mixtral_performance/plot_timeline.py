"""Render measured worker activity on the eight physical XCDs (layer 21)."""

import argparse
import gzip
import json
import lzma
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

MODES = ["plain", "compiled", "w13", "w2", "both"]
LABELS = {
    "plain": "Ordinary",
    "compiled": "Compiled, no gang",
    "w13": "W13 gang",
    "w2": "W2 gang",
    "both": "W13 + W2 gang",
    "row1-compiled": "One row / no gang",
    "row1-both": "One row / both gang",
}
COLORS = {"w13": "#19735d", "w2": "#aa426c", "other": "#455d80"}


def render(root, worker, windows, modes, step, filename):
    samples = {
        m: next(s for s in worker[m] if s["step"] == step)["workers"] for m in modes
    }
    max_us = max(row[-1] for mode in modes for row in samples[mode])
    bins = 500
    edges = np.linspace(0, max_us, bins + 1)
    dt = edges[1]
    fig, axes = plt.subplots(
        len(modes),
        1,
        figsize=(10, 1.25 * len(modes) + 1.28),
        sharex=True,
        squeeze=False,
    )
    colors = np.stack([matplotlib.colors.to_rgb(c) for c in COLORS.values()])
    for ax, mode in zip(axes.flat, modes):
        cap = next(s for s in windows[mode] if s["step"] == step and s["trial"] == 0)
        n = np.array(cap["workers_per_xcd"])
        use = np.zeros((8, bins, 3))
        for _, x, stage, _, a, b in samples[mode]:
            j = {"w13": 0, "w2": 1}.get(stage, 2)
            lo = min(bins - 1, int(a / dt))
            hi = min(bins - 1, int(b / dt))
            i = np.arange(lo, hi + 1)
            use[x, i, j] += np.maximum(
                0, np.minimum(edges[i + 1], b) - np.maximum(edges[i], a)
            ) / (dt * n[x])
        if use.sum(-1).max() > 1.02:
            raise ValueError("a worker's recorded tasks overlap")
        # Linear mixing: idle worker-time is white.
        rgb = np.clip(1 - use.sum(-1, keepdims=True) + use @ colors, 0, 1)
        ax.imshow(
            rgb,
            extent=[0, max_us / 1000, 7.5, -0.5],
            interpolation="nearest",
            aspect="auto",
        )
        ax.set_yticks([0, 3, 7], ["0", "3", "7"], fontsize=8)
        ax.set_ylabel("XCD", fontsize=8)
        ax.set_title(
            LABELS[mode], loc="left", fontsize=10, fontweight="semibold", pad=2
        )
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1, 0].set_xlabel("Time from first layer-21 task (ms)")
    phase = "Prefill" if step == 1 else "Decode step 8"
    fig.suptitle(
        f"Mixtral-8x7B on MI300X  |  {phase}  |  Layer 21",
        x=0.075,
        y=0.99,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    fig.legend(
        [Patch(facecolor=c) for c in COLORS.values()],
        ["W13", "W2", "Other tasks"],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.992),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(
        top=1 - 0.55 / fig.get_figheight(),
        bottom=0.55 / fig.get_figheight(),
        left=0.075,
        right=0.985,
        hspace=0.52,
    )
    fig.savefig(root / filename, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    load = lambda n: json.loads(lzma.decompress((args.results / n).read_bytes()))
    worker = load("layer21-workers.json.xz")
    windows = load("xcd-windows.json.xz")
    render(args.results, worker, windows, MODES, 1, "xcd-prefill.png")
    render(args.results, worker, windows, MODES, 8, "xcd-decode.png")
    render(
        args.results,
        worker,
        windows,
        ["row1-compiled", "row1-both"],
        8,
        "xcd-one-row.png",
    )
    write_perfetto(args.results / "layer21-decode-perfetto.json.gz", worker, LABELS)


def write_perfetto(path, worker, labels):
    # One Perfetto process per mode and physical XCD, one thread track per worker.
    events = []
    for index, (mode, data) in enumerate(worker.items()):
        rows = next(s for s in data if s["step"] == 8)["workers"]
        for x in range(8):
            events.append(
                {
                    "ph": "M",
                    "name": "process_name",
                    "pid": 8 * index + x,
                    "tid": 0,
                    "args": {"name": f"{labels[mode]} / XCD {x}"},
                }
            )
        for w, x, stage, task, a, b in rows:
            events.append(
                {
                    "ph": "X",
                    "name": stage,
                    "pid": 8 * index + x,
                    "tid": w,
                    "ts": a,
                    "dur": round(b - a, 3),
                    "args": {"task": task},
                }
            )
    with gzip.open(path, "wt", encoding="utf8") as f:
        json.dump(
            {"traceEvents": events, "displayTimeUnit": "ms"}, f, separators=(",", ":")
        )


if __name__ == "__main__":
    main()
