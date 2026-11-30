"""Compare DiT-512 B4 clean launches, worker intervals and scheduler-only completion stamps."""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from summarize_mi300x_dit_gang import same_bf16_bits, trace_summary

sys.path.insert(0, str(Path(__file__).resolve().parent / "mixtral_performance"))
from analyze import worker_metadata
from check_barriers import worker_assembly, worker_text

POLICIES = ("plain", "compiled", "both")


def build_evidence(root):
    builds = {}
    for policy in POLICIES:
        rows, assembly = {}, {}
        for mode in ("clean", "trace", "dispatch"):
            jit = root / f"{mode}-{policy}" / "permanent_output_dir"
            metadata = worker_metadata(jit)
            elf = next(jit.glob("*gfx942"))
            _, assembly[mode] = worker_assembly(elf)
            with (jit / "task_graph.json").open("rb") as f:
                graph_digest = hashlib.file_digest(f, "sha256").hexdigest()
            rows[mode] = dict(metadata=metadata, graph_sha256=graph_digest,
                              worker_sha256=hashlib.sha256(worker_text(elf)).hexdigest(),
                              instructions=len(assembly[mode]))
        if len({r["graph_sha256"] for r in rows.values()}) != 1:
            raise ValueError(f"probes changed the task graph for {policy}")
        rows["scheduler_worker_normalized_isa_equal"] = assembly["clean"] == assembly["dispatch"]
        builds[policy] = rows
    if builds["plain"]["clean"]["graph_sha256"] != builds["compiled"]["clean"]["graph_sha256"]:
        raise ValueError("ordinary controls use different graphs")
    return builds


def dependency_topology(root, policy):
    # The trace map and clean build use identical descriptor numbering (graph SHA checked).
    clean = root / f"clean-{policy}" / "permanent_output_dir"
    with (clean / "task_graph.json").open() as f:
        tasks = json.load(f)["all_tasks"]
    with np.load(root / f"trace-{policy}" / "trace-nodes.npz") as nodes:
        task_nodes = nodes["task_node"]
        operators = nodes["operator"]
        layers = nodes["layer"]
    # Use one representative block. Count distinct images whose tasks wait on an event.
    result = {}
    for producer, consumer in (("attn_qkv", "attn"), ("mlp_fc1", "gelu"), ("mlp_fc2", "gate")):
        node, = np.flatnonzero((layers == 13) & (operators == producer))
        if operators[node+1] != consumer:
            raise ValueError("unexpected consumer")
        triggers = {tasks[int(i)]["trigger_event"] for i in np.flatnonzero(task_nodes == node)}
        images = {}
        for i in np.flatnonzero(task_nodes == node+1):
            task = tasks[int(i)]
            output = task["outputs"][0]
            image = output["offset"] // (2 * output["strides"][0])
            images.setdefault(task["dependent_event"], set()).add(image)
        if set(images) != triggers or set.union(*images.values()) != set(range(4)):
            raise ValueError("dependency coverage mismatch")
        result[producer+"->"+consumer] = {
            "dependency_events": len(images),
            "images_per_event_range": [min(map(len, images.values())), max(map(len, images.values()))],
        }
    # For every layer, verify the identity of the four ordered 32-event ranges.
    for node in np.flatnonzero(operators == "attn"):
        owners = {}
        for i in np.flatnonzero(task_nodes == node):
            t = tasks[int(i)]
            o = t["outputs"][0]
            owners.setdefault(t["trigger_event"], set()).add(o["offset"] // (2 * o["strides"][0]))
        order = [owners[e] for e in sorted(owners)]
        if order != [{image} for image in range(4) for _ in range(32)]:
            raise ValueError("attention event ranges do not match the four images")
    result["attention_output_groups_per_image"] = 32
    return result


def scheduler_metrics(data, events):
    stamps = np.array(data["stamps_ms_by_trial_xcd"])
    complete = np.array(data["completion_ms"])
    launch = np.array(data["launch_ms"])
    groups = data["groups"]
    if stamps.shape != (3, 8, 3) or complete.shape != (3, 225):
        raise ValueError("expected three full scheduler observations")
    increments = np.diff(complete, axis=1)
    if (increments < 0).any():
        raise ValueError("stage observations out of order")
    stages = {"scan_start_to_embedding": complete[:, 0]}
    for name in dict.fromkeys(stage for _, stage in groups[1:]):
        columns = [i for i, (_, stage) in enumerate(groups[1:]) if stage == name]
        if len(columns) != 28:
            raise ValueError(name)
        stages[name] = increments[:, columns].sum(axis=1)
    stages["outer_launch_and_model_tail"] = launch - complete[:, -1]
    if not np.allclose(sum(stages.values()), launch):
        raise ValueError("clock decomposition did not close")
    # The observer polls events in ascending order. These are elapsed windows
    # between observed prefixes of completed images, including cross-image overlap.
    with np.load(events) as raw:
        ticks = raw["ticks"]
        ends = raw["group_ends"]
        per_image = np.zeros((len(launch), 4))
        for i, (_, stage) in enumerate(groups):
            if stage != "attn":
                continue
            left = ends[i-1]
            if ends[i] - left != 128:
                raise ValueError("unexpected attention event grouping")
            cuts = left + np.arange(5)*32
            per_image += np.diff(ticks[:, cuts], axis=1) * float(raw["ns_tick"]) / 1e6
        if not np.allclose(per_image.sum(axis=1), stages["attn"]):
            raise ValueError("attention event windows did not close")
    # Means over paired runs retain additivity. Rows are ordered completion milestones.
    return {
        "launch_ms": launch.tolist(),
        "attention_image_completion_windows_ms": per_image.tolist(),
        "stage_ms_trials": {k: v.tolist() for k, v in stages.items()},
        "mean_stage_ms": {k: float(v.mean()) for k, v in stages.items()},
        "dispatch_scan_slowest_ms": np.max(stamps[:, :, 1]-stamps[:, :, 0], axis=1).tolist(),
        "dispatch_enqueue_slowest_ms": np.max(stamps[:, :, 2]-stamps[:, :, 1], axis=1).tolist(),
        "dispatch_envelope_ms": (stamps[:, :, 2].max(axis=1)-stamps[:, :, 0].min(axis=1)).tolist(),
    }


def operator_windows(folder, trial):
    name = "xcd.csv.gz" if trial == 0 else f"xcd-{trial}.csv.gz"
    with gzip.open(folder / name, "rt") as f:
        rows = [r for r in csv.DictReader(f) if 0 <= int(r["block"]) < 28]
    out = {}
    for op in ("attn_qkv", "attn", "attn_proj", "mlp_fc1", "gelu", "mlp_fc2"):
        work = np.zeros(8)
        spans, spreads = [], []
        for layer in range(28):
            cells = [r for r in rows if r["operator"] == op and int(r["block"]) == layer]
            if len(cells) != 8:
                raise ValueError(f"missing XCD for block {layer} {op}")
            starts = [float(r["begin_us"]) for r in cells]
            ends = [float(r["end_us"]) for r in cells]
            for r in cells:
                work[int(r["xcd"])] += float(r["worker_us"]) / 1000
            spans.append((max(ends) - min(starts)) / 1000)
            spreads.append(max(ends) - min(ends))
        out[op] = {"sum_layer_spans_ms": sum(spans), "per_xcd_worker_ms": work.tolist(),
                   "median_layer_span_ms": statistics.median(spans),
                   "median_xcd_end_spread_us": statistics.median(spreads)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    archive = Path(__file__).resolve().parents[1] / "docs/results/2026-11-30-MI300X-DiT-XL-2-512"
    expected = load_file(archive / "b4-plain/outputs.safetensors")
    ref = json.loads((archive / "ref-b4/result.json").read_text())
    builds = root / "builds.json"
    if (root / "clean-plain/permanent_output_dir").is_dir():
        builds.write_text(json.dumps(build_evidence(root), indent=2) + "\n")
    topology = root / "dependencies.json"
    if (root / "clean-plain/permanent_output_dir").is_dir():
        topology.write_text(json.dumps({p: dependency_topology(root, p) for p in ("plain", "both")},
                                       indent=2) + "\n")
    evidence = json.loads(builds.read_text())
    summary = {}
    for policy in POLICIES:
        runs = {}
        for mode in ("clean", "trace", "dispatch"):
            path = root / f"{mode}-{policy}"
            row = json.loads((path / "result.json").read_text())
            actual = load_file(path / "outputs.safetensors")
            if (actual.keys() != expected.keys() or not all(
                    same_bf16_bits(expected[k], actual[k]) for k in expected)):
                raise ValueError(f"{path}: BF16 output differs from ordinary archive")
            if (row["checkpoint_sha256"] != ref["checkpoint_sha256"] or row["policy"] != policy
                    or (row["batch"], row["blocks"], row["tokens"]) != (4, 28, 1024)):
                raise ValueError(f"{path}: configuration mismatch")
            runs[mode] = row
        raw = runs["trace"]["trace"]
        traces = [trace_summary(root / f"trace-{policy}", i) for i in range(len(raw["launch_ms"]))]
        for i, tr in enumerate(traces):
            tr["operators"] = operator_windows(root / f"trace-{policy}", i)
        if len(traces) != 3:
            raise ValueError("expected three worker traces")
        for tr in traces:
            if tr["workers"] != 296 or not all(
                    v["gang"] == (policy == "both") for v in tr["projections"].values()):
                raise ValueError("worker coverage or projection type mismatch")
        clean = runs["clean"]["median_ms"]
        sched = scheduler_metrics(runs["dispatch"]["dispatch"], root / f"dispatch-{policy}/stage-events.npz")
        summary[policy] = {
            "previous_clean_ms": json.loads((archive / f"b4-{policy}/result.json").read_text())["median_ms"],
            "clean_ms": clean,
            "worker_probe_off_ms": runs["trace"]["median_ms"],
            "worker_probe_on_ms": raw["launch_ms"],
            "worker_probe_overhead_pct": 100*(statistics.median(raw["launch_ms"])/clean-1),
            "scheduler_probe_off_ms": runs["dispatch"]["median_ms"],
            "scheduler_probe_overhead_pct": 100*(statistics.median(sched["launch_ms"])/clean-1),
            "scheduler_worker_isa_match": evidence[policy]["scheduler_worker_normalized_isa_equal"],
            "scheduler": sched,
            "worker_trials": traces,
        }
    (root / "attribution.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
