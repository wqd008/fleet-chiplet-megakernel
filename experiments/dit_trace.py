"""Record one full denoiser launch and report task time per operator and physical XCD."""

import csv
import ctypes
import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "mixtral_performance"))
from trace_capture import Capture


def capture_forward(fleet, x, t, y, trials=1):
    expected = fleet(x, t, y).clone()
    capture = Capture(fleet.mpk.num_workers, {1: 1})
    launch_ms = []
    for trial in range(trials):
        capture.reset(trial)
        capture.before(0, fleet.batch)
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fleet.mpk()
        stop.record()
        stop.synchronize()
        launch_ms.append(start.elapsed_time(stop))
        capture.after(0, fleet.batch)
        if not torch.equal(fleet.output, expected):
            raise ValueError("worker probe changed output")
    graph = json.loads(Path("permanent_output_dir/task_graph.json").read_bytes())
    token_count = (fleet.latent.shape[-1] // 2) ** 2
    names, mapping = [], {}
    layer = -1
    ids, stripes = [], []
    for task in graph["all_tasks"]:
        if task["task_type"] not in (186, 187):
            ids.append(-1)
            stripes.append(-1)
            continue
        dest = task["outputs"][0]["base_ptr"]
        if dest not in mapping:
            op = dest.rsplit("_", 1)[0]
            if op in ("linear", "gang_linear"):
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
        stripe = -1
        if names[ids[-1]][1] in ("attn_qkv", "mlp_fc1", "mlp_fc2"):
            output = task["outputs"][0]
            # FullTaskDesc serializes byte offsets and element strides.
            width = output["strides"][1]
            stripe = (
                output["offset"] // (fleet.output.element_size() * width) % token_count
            ) // (token_count // 8)
        stripes.append(stripe)
    np.savez_compressed(
        "trace-nodes.npz",
        task_node=np.asarray(ids, dtype=np.int16),
        task_token_stripe=np.asarray(stripes, dtype=np.int8),
        layer=[i for i, _ in names],
        operator=[op for _, op in names],
    )
    runs = []
    for trial in range(trials):
        csv_name = "xcd.csv.gz" if trial == 0 else f"xcd-{trial}.csv.gz"
        with np.load(f"trace-{trial}-1.npz") as d:
            runs.append(_interval_summary(d, graph, names, ids, capture, fleet, csv_name))
    return dict(runs[0], trials=runs, launch_ms=launch_ms, capacity=capture.capacity)


def _interval_summary(d, graph, names, ids, capture, fleet, csv_name):
    keep = np.isin(d["kind"], (186, 187))
    task = d["task"][keep]
    if len(np.unique(task)) != sum(i >= 0 for i in ids):
        raise ValueError("incomplete descriptor coverage")
    gang = d["kind"][keep] == 187
    if np.count_nonzero(~gang) != np.unique(task[~gang]).size:
        raise ValueError("duplicate ordinary descriptor")
    node_idx = np.asarray(ids)[task]
    xcd = d["xcd"][keep]
    # One descriptor per token stripe, broadcast to workers on its
    # physical XCD. The host emits the eight stripes in ascending order.
    population = np.bincount(capture.xcd[: fleet.mpk.num_workers], minlength=8)
    for node in np.unique(node_idx[gang]):
        mask = (node_idx == node) & gang
        descs = np.unique(task[mask])
        if len(descs) != 8 or not np.array_equal(
            np.searchsorted(descs, task[mask]), xcd[mask]
        ):
            raise ValueError("gang stripe executed on the wrong physical XCD")
        tiles = [graph["all_tasks"][int(desc)]["n_tile_count"] for desc in descs]
        if not np.array_equal(
            np.bincount(xcd[mask], minlength=8), np.minimum(tiles, population)
        ):
            raise ValueError("incomplete XCD-local gang worker coverage")
        participants = np.column_stack((task[mask], d["worker"][keep][mask]))
        if len(np.unique(participants, axis=0)) != len(participants):
            raise ValueError("duplicate gang broadcast to the same worker")
    groups = node_idx * 8 + xcd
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
    with gzip.open(csv_name, "wt", newline="") as f:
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
        "descriptors": len(np.unique(task)),
        "gang_descriptors": len(np.unique(task[gang])),
        "worker_intervals": len(task),
        "physical_xcds": np.unique(d["xcd"][keep]).tolist(),
        "span_ms": float(ends.max()) / 1000,
        "time_unit_ns_per_tick": float(d["ns_tick"]),
    }


def _stage_events():
    """Return all producer-completion counters at each ordered block boundary."""
    graph = json.loads(Path("permanent_output_dir/task_graph.json").read_bytes())
    grouped = {}
    last_output = None
    layer = -1
    for task in graph["all_tasks"]:
        if task["task_type"] not in (186, 187):
            continue
        output = task["outputs"][0]["base_ptr"]
        if output != last_output:
            op = output.rsplit("_", 1)[0]
            stage = None
            if op in ("linear", "gang_linear"):
                name = task["inputs"][1]["base_ptr"]
                match = re.fullmatch(r"blocks_(\d+)_(.+)_weight", name)
                if match:
                    layer = int(match[1])
                    op = match[2]
                else:
                    layer = -1
            if op == "add_pos":
                stage = "embedding"
            elif layer >= 0:
                if op == "norm":
                    stage = "norm1" if (layer, "norm1") not in grouped else "norm2"
                elif op in ("attn_qkv", "attn", "mlp_fc1", "gelu", "mlp_fc2"):
                    stage = op
                elif op == "gate" and (layer, "mlp_fc2") in grouped:
                    stage = "block_end"
            last_output = output
        if stage:
            grouped.setdefault((layer, stage), set()).add(task["trigger_event"])
    order = ("norm1", "attn_qkv", "attn", "norm2", "mlp_fc1", "gelu", "mlp_fc2", "block_end")
    if list(grouped) != [(-1, "embedding"), *((i, s) for i in range(28) for s in order)]:
        raise ValueError("missing or reordered DiT completion groups")
    ids = np.array([ev for group in grouped.values() for ev in sorted(group)], np.int32)
    if np.unique(ids).size != len(ids) or np.any(ids < 0) or ids.max() >= len(graph["all_events"]):
        raise ValueError("invalid or shared completion event")
    ends = np.cumsum([len(v) for v in grouped.values()]) - 1
    return list(grouped), ids, ends


def capture_dispatch(fleet, stages=False):
    """Observe both pre-dispatch passes from each XCD's scheduler, without worker probes."""
    lib = ctypes.CDLL(str(next(Path("permanent_output_dir").glob("*.so")).resolve()))
    lib.watch_configure.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.watch_dispatch.argtypes = [ctypes.c_void_p]

    def stamp():
        tick = ctypes.c_uint64()
        before = time.perf_counter_ns()
        if lib.watch_clock(ctypes.byref(tick)):
            raise RuntimeError("clock read failed")
        return (before + time.perf_counter_ns()) / 2, tick.value

    stamp()
    rates = []
    for _ in range(3):
        a, x = stamp()
        time.sleep(0.12)
        b, y = stamp()
        rates.append((b - a) / (y - x))
    ns_tick = float(np.median(rates))
    # Event 2 is the first compute dependency. Enabling the existing scheduler
    # observer also enables the three dispatch timestamps on each scheduler.
    groups, ids, ends = _stage_events() if stages else ([], np.array([2], np.int32), [])
    lib.watch_read.argtypes = [ctypes.c_void_p, ctypes.c_int]
    if lib.watch_configure(ids.ctypes.data, len(ids)):
        raise RuntimeError("dispatch probe enable failed")
    samples, launch_ms, observed, raw_dispatch = [], [], [], []
    expected = fleet.output.clone()
    try:
        for _ in range(3):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            fleet.mpk()
            stop.record()
            stop.synchronize()
            launch_ms.append(start.elapsed_time(stop))
            if not torch.equal(expected, fleet.output):
                raise ValueError("dispatch probe changed output")
            ticks = np.zeros((8, 3), np.uint64)
            if (
                lib.watch_dispatch(ticks.ctypes.data)
                or (ticks == 0).any()
                or (ticks[:, 1:] < ticks[:, :-1]).any()
            ):
                raise ValueError("incomplete dispatch stamps")
            raw_dispatch.append(ticks)
            if stages:
                seen = np.zeros(len(ids), np.uint64)
                if (lib.watch_read(seen.ctypes.data, len(ids)) or (seen == 0).any()
                        or (seen[1:] < seen[:-1]).any() or seen[0] < ticks.min()):
                    raise ValueError("incomplete or unordered DiT stage timestamps")
                observed.append(seen)
            origin = ticks.min()
            samples.append(((ticks - origin) * ns_tick / 1e6).tolist())
    finally:
        if lib.watch_configure(None, 0):
            raise RuntimeError("dispatch probe disable failed")
    result = {"ns_tick": ns_tick, "stamps_ms_by_trial_xcd": samples, "launch_ms": launch_ms}
    if stages:
        np.savez_compressed("stage-events.npz", ids=ids, group_ends=ends,
                            ticks=observed, dispatch=raw_dispatch, ns_tick=ns_tick)
        result["groups"] = groups
        result["completion_ms"] = [
            ((seen[ends] - ticks.min()) * ns_tick / 1e6).tolist()
            for seen, ticks in zip(observed, raw_dispatch, strict=True)
        ]
    return result
