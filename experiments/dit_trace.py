"""Record one full denoiser launch and report task time per operator and physical XCD."""

import csv
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "mixtral_performance"))
from trace_capture import Capture


def capture_forward(fleet, x, t, y):
    expected = fleet(x, t, y).clone()
    capture = Capture(fleet.mpk.num_workers, {1: 1})
    capture.reset(0)
    capture.before(0, fleet.batch)
    actual = fleet(x, t, y)
    capture.after(0, fleet.batch)
    if not torch.equal(actual, expected):
        raise ValueError("worker probe changed output")
    graph = json.loads(Path("permanent_output_dir/task_graph.json").read_bytes())
    names, mapping = [], {}
    layer = -1
    ids = []
    for task in graph["all_tasks"]:
        if task["task_type"] != 186:
            ids.append(-1)
            continue
        dest = task["outputs"][0]["base_ptr"]
        if dest not in mapping:
            op = dest.rsplit("_", 1)[0]
            if op == "linear":
                weight = task["inputs"][1]["base_ptr"]
                match = re.match(r"blocks_(\d+)_(.+)_weight", weight)
                if match:
                    layer = int(match[1])
                    op = match[2]
                else:
                    if weight.startswith("final_layer"):
                        layer = 28
                    op = weight.removesuffix("_weight")
            mapping[dest] = len(names)
            names.append((layer, op))
        ids.append(mapping[dest])
    np.savez_compressed(
        "trace-nodes.npz",
        task_node=np.asarray(ids, dtype=np.int16),
        layer=[i for i, _ in names],
        operator=[op for _, op in names],
    )
    with np.load("trace-0-1.npz") as d:
        keep = d["kind"] == 186
        task = d["task"][keep]
        if len(np.unique(task)) != sum(i >= 0 for i in ids):
            raise ValueError("incomplete descriptor coverage")
        groups = np.asarray(ids)[task] * 8 + d["xcd"][keep]
        begin, end = d["begin"][keep], d["end"][keep]
        origin = begin.min()
        unit = float(d["ns_tick"]) / 1000
        starts = (begin - origin) * unit
        ends = (end - origin) * unit
        size = len(names) * 8
        lo, hi = np.full(size, np.inf), np.zeros(size)
        np.minimum.at(lo, groups, starts)
        np.maximum.at(hi, groups, ends)
        work = np.bincount(groups, weights=ends - starts, minlength=size)
        count = np.bincount(groups, minlength=size)
        with gzip.open("xcd.csv.gz", "wt", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "node",
                    "block",
                    "operator",
                    "xcd",
                    "begin_us",
                    "end_us",
                    "worker_us",
                    "tasks",
                ]
            )
            for g in np.flatnonzero(count):
                writer.writerow(
                    [
                        g // 8,
                        *names[g // 8],
                        g % 8,
                        round(lo[g], 3),
                        round(hi[g], 3),
                        round(work[g], 3),
                        count[g],
                    ]
                )
        return {
            "descriptors": len(task),
            "physical_xcds": np.unique(d["xcd"][keep]).tolist(),
            "span_ms": float(ends.max()) / 1000,
            "time_unit_ns_per_tick": float(d["ns_tick"]),
        }
