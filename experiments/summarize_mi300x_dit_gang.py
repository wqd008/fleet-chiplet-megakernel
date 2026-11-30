"""Compare DiT latency, verify bitwise output across policies and summarize XCD traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

POLICIES = ("plain", "compiled", "qkv", "mlp", "both")
PROJECTIONS = ("attn_qkv", "mlp_fc1", "mlp_fc2")


def same_bf16_bits(a, b):
    return a.dtype == b.dtype == torch.bfloat16 and torch.equal(
        a.view(torch.int16), b.view(torch.int16)
    )


def trace_summary(path, trial=0):
    with np.load(path / f"trace-{trial}-1.npz") as d, np.load(
        path / "trace-nodes.npz"
    ) as nodes:
        keep = np.isin(d["kind"], (186, 187))
        task = d["task"][keep]
        kind = d["kind"][keep]
        xcd = d["xcd"][keep]
        worker = d["worker"][keep]
        groups = nodes["task_node"][task]
        stripes = nodes["task_token_stripe"][task]
        origin = d["begin"][keep].min()
        unit = float(d["ns_tick"]) / 1e6
        starts = (d["begin"][keep] - origin) * unit
        ends = (d["end"][keep] - origin) * unit
        layers = nodes["layer"]
        ops = nodes["operator"]
    duration = ends - starts
    span = ends.max()
    counts = np.bincount(groups)
    size = len(counts) * 8
    gx = groups * 8 + xcd
    lo = np.full(size, np.inf)
    hi = np.full(size, -np.inf)
    np.minimum.at(lo, gx, starts)
    np.maximum.at(hi, gx, ends)
    lo, hi = lo.reshape(-1, 8), hi.reshape(-1, 8)
    first, last = lo.min(1), hi.max(1)
    work = np.bincount(groups, weights=duration)
    xwork = np.bincount(xcd, weights=duration)
    stage = {}
    for op in PROJECTIONS:
        ids = np.flatnonzero((ops == op) & (layers >= 0) & (layers < 28))
        assert (
            len(ids) == 28
            and np.all(np.isfinite(lo[ids]))
            and np.all(np.isfinite(hi[ids]))
        )
        k = np.isin(groups, ids)
        owners = np.unique(np.column_stack((groups[k], stripes[k], xcd[k])), axis=0)
        _, xcds_per_stripe = np.unique(owners[:, :2], axis=0, return_counts=True)
        assert len(xcds_per_stripe) == 28 * 8
        if np.all(kind[k] == 187):
            assert np.array_equal(stripes[k], xcd[k])
        stage[op] = {
            "xcds_per_stripe_range": [
                int(xcds_per_stripe.min()),
                int(xcds_per_stripe.max()),
            ],
            "descriptors": len(np.unique(task[k])),
            "worker_intervals": int(k.sum()),
            "sum_worker_ms": float(work[ids].sum()),
            "median_node_span_us": float(np.median(last[ids] - first[ids]) * 1000),
            "median_xcd_finish_spread_us": float(
                np.median(np.ptp(hi[ids], axis=1)) * 1000
            ),
            "median_workers_in_interval": float(
                np.median(work[ids] / (last[ids] - first[ids]))
            ),
            "per_xcd_worker_ms": np.bincount(
                xcd[k], weights=duration[k], minlength=8
            ).tolist(),
            "gang": bool(np.all(kind[k] == 187)),
        }
        assert np.all(kind[k] == (187 if stage[op]["gang"] else 186))
    transitions = {}
    for producer, consumer in (
        ("attn_qkv", "attn"),
        ("mlp_fc1", "gelu"),
        ("gelu", "mlp_fc2"),
        ("mlp_fc2", "gate"),
    ):
        ids = np.flatnonzero((ops == producer) & (layers >= 0) & (layers < 28))
        assert np.all(ops[ids + 1] == consumer)
        transitions[producer + "->" + consumer] = float(
            np.median(first[ids + 1] - last[ids]) * 1000
        )
    return {
        "median_transition_us": transitions,
        "span_ms": float(span),
        "descriptors": len(np.unique(task)),
        "intervals": len(task),
        "workers": len(np.unique(worker)),
        "xcd_worker_ms": xwork.tolist(),
        "total_worker_ms": float(work.sum()),
        "worker_interval_fraction": float(work.sum() / (span * len(np.unique(worker)))),
        "projections": stage,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--forward-only", action="store_true",
                   help="use ref-b1/ref-b4 from this run and summarize uninstrumented timing")
    args = p.parse_args()
    root = args.root
    result = {"batch": {}, "trace": {}}
    for batch in (1, 4):
        data = {}
        baseline = load_file(root / f"b{batch}-plain" / "outputs.safetensors")
        archive = (
            Path(__file__).resolve().parents[1]
            / "docs/results/2026-11-29-MI300X-DiT-BF16"
            / f"b{batch}-bf16/forward.safetensors"
        )
        if args.forward_only:
            archive = root / f"ref-b{batch}" / "forward.safetensors"
        assert same_bf16_bits(baseline["fixed"], load_file(archive)["fleet_output"])
        for policy in POLICIES:
            path = root / f"b{batch}-{policy}"
            row = json.loads((path / "result.json").read_text())
            assert row["batch"] == batch and row["policy"] == policy
            actual = load_file(path / "outputs.safetensors")
            assert actual.keys() == baseline.keys()
            for name, v in actual.items():
                assert same_bf16_bits(v, baseline[name]), (batch, policy, name)
            data[policy] = {
                "median_ms": row["median_ms"],
                "range_ms": [min(row["launch_ms"]), max(row["launch_ms"])],
                "bitwise_cases": sorted(actual),
            }
        for v in data.values():
            v["speedup_vs_plain"] = data["plain"]["median_ms"] / v["median_ms"]
            v["latency_change_vs_compiled_pct"] = 100 * (
                v["median_ms"] / data["compiled"]["median_ms"] - 1
            )
        result["batch"][batch] = data
    for policy in (() if args.forward_only else POLICIES):
        path = root / f"trace-{policy}"
        t = trace_summary(path)
        for op in PROJECTIONS:
            assert t["projections"][op]["gang"] == (
                policy == "both" or policy == ("qkv" if op == "attn_qkv" else "mlp")
            )
        expected = load_file(root / "b1-plain" / "outputs.safetensors")
        actual = load_file(path / "outputs.safetensors")
        assert expected.keys() == actual.keys() and all(
            same_bf16_bits(a, actual[k]) for k, a in expected.items()
        )
        result["trace"][policy] = t
    dispatch = {}
    if any(root.glob("dispatch-*/result.json")):
        for policy in ("plain", "compiled", "both"):
            run = json.loads((root / f"dispatch-{policy}/result.json").read_text())
            t = np.asarray(run["dispatch"]["stamps_ms_by_trial_xcd"])
            assert t.shape == (3, 8, 3) and np.all(np.diff(t, axis=2) >= 0)
            # Per trial take the slowest local scheduler, then median of trials.
            dispatch[policy] = {
                "event_count_scan_ms": float(
                    np.median((t[:, :, 1] - t[:, :, 0]).max(axis=1))
                ),
                "enqueue_ms": float(np.median((t[:, :, 2] - t[:, :, 1]).max(axis=1))),
                "full_window_ms": float(
                    np.median(t[:, :, 2].max(axis=1) - t[:, :, 0].min(axis=1))
                ),
            }
        result["dispatch"] = dispatch
    (root / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
