"""Audit full-decoder performance and the shared/routed dependency join on MI300X."""

import argparse
import hashlib
import json
import lzma
import re
import statistics as st
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.mixtral_performance.analyze import (
    POLICIES,
    profile,
    timings,
    worker_metadata,
    write,
)

DEST = {
    "embedding": "embed",
    "qkv": "qkv",
    "attention": "attention",
    "post_attention": "o_residual",
    "dense_gate_up": "dense_w13",
    "dense_act": "dense_silu",
    "shared_gate_up": "shared_w13",
    "shared_act": "shared_silu",
    "shared": "shared_w2",
    "gate_logits": "gate",
    "route_weights": "router",
    "expert_gate_up": "w13",
    "expert_act": "silu",
    "expert_down": "w2",
    "layer_output": "residual",
    "vocab_logits": "lm_head",
    "best_values": "argmax_a",
    "next_token": "argmax_b",
}
STAGES = (*DEST.values(), "norm1", "norm2", "dense_w2", "merge", "final_norm")


def task_metadata(path):
    layer = -1
    rows = []
    for task in json.loads(path.read_bytes())["all_tasks"]:
        dest = (task["outputs"] or [{}])[0].get("base_ptr")
        if dest == "norm":
            w = task["inputs"][1]["base_ptr"]
            if w == "model_norm_weight":
                layer, stage = 28, "final_norm"
            else:
                m = re.fullmatch(
                    r"model_layers_(\d+)_(input|post_attention)_layernorm_weight", w
                )
                layer = int(m[1])
                stage = "norm1" if m[2] == "input" else "norm2"
        elif dest == "ffn_output":
            stage = "merge" if layer else "dense_w2"
        else:
            stage = DEST[dest] if dest else None
        index = (layer + 1) * len(STAGES) + STAGES.index(stage) if stage else -1
        rows.append((index, task["task_type"]))
    return np.asarray(rows)


def joins(folder, captures):
    """Measure from the last worker end-stamp for the actual producer event of each merge."""
    graph = folder / "permanent_output_dir/task_graph.json"
    tasks = json.loads(graph.read_bytes())["all_tasks"]
    meta = task_metadata(graph)[:, 0]
    deps = np.array([t["dependent_event"] for t in tasks], dtype=np.int64)
    triggers = np.array([t["trigger_event"] for t in tasks], dtype=np.int64)
    for cap in captures:
        with np.load(folder / f"trace-{cap['trial']}-{cap['step']}.npz") as d:
            ids = d["task"]
            groups = meta[ids]
            lo = d["begin"].min()
            factor = float(d["ns_tick"]) / 1000
            begin, end = (d["begin"] - lo) * factor, (d["end"] - lo) * factor
            intervals = []
            for layer in range(1, 28):

                def mask(stage):
                    return groups == (layer + 1) * len(STAGES) + STAGES.index(stage)

                shared_start = begin[mask("shared_w13")].min()
                shared_end = end[mask("shared_w2")].max()
                gate_start = begin[mask("gate")].min()
                w2, merge = mask("w2"), mask("merge")
                routed_end, merge_first = end[w2].max(), begin[merge].min()
                producer = triggers[ids[w2]]
                consumer = deps[ids[merge]]
                if set(consumer) != set(producer):
                    raise ValueError(
                        "merge dependency does not match routed W2 trigger"
                    )
                ready = {
                    e: max(shared_end, end[w2][producer == e].max())
                    for e in set(producer)
                }
                waits = begin[merge] - [ready[e] for e in consumer]
                if waits.min() < 0 or gate_start < shared_end:
                    raise ValueError(f"invalid dependency order in layer {layer}")
                intervals.append(
                    {
                        "layer": layer,
                        "shared_span_us": shared_end - shared_start,
                        "shared_end_to_gate_us": gate_start - shared_end,
                        "routed_span_us": routed_end - gate_start,
                        "shared_ready_to_merge_first_us": merge_first - shared_end,
                        "first_merge_minus_last_w2_us": merge_first - routed_end,
                        "last_w2_to_merge_end_us": end[merge].max() - routed_end,
                        "merge_dependencies": len(ready),
                        "merge_tasks": len(waits),
                        "merge_ready_to_start_us": dict(
                            zip(
                                ("min", "p50", "p95", "max"),
                                np.percentile(waits, [0, 50, 95, 100]).tolist(),
                            )
                        ),
                    }
                )
            cap["joins"] = intervals


def summarize(captures):
    result = {}
    for step in sorted({c["step"] for c in captures}):
        cs = [c for c in captures if c["step"] == step]
        if len(cs) != 3 or not all(c["routes"] == cs[0]["routes"] for c in cs):
            raise ValueError("invalid three-trial routing sample")
        stages, workers, phases, waits = (defaultdict(list) for _ in range(4))
        for c in cs:
            by_layer = defaultdict(list)
            sums = defaultdict(lambda: np.zeros(8))
            for layer, op, x, a, b, work, n in c["intervals"]:
                by_layer[layer, op].append((a, b))
                sums[op][x] += work
            for op in STAGES:
                stages[op].append(
                    sum(
                        max(b for a, b in v) - min(a for a, b in v)
                        for (l, s), v in by_layer.items()
                        if s == op
                    )
                    / 1000
                )
                workers[op].append(sums[op] / 1000)
            for k in c["joins"][0]:
                if k.endswith("_us") and k != "merge_ready_to_start_us":
                    phases[k].append(sum(l[k] for l in c["joins"]) / 1000)
            for q in ("p50", "p95"):
                waits[q].append(
                    st.median(l["merge_ready_to_start_us"][q] for l in c["joins"])
                )
        result[step] = {
            "instrumented_span_ms": st.median(c["span_us"] for c in cs) / 1000,
            "valid_experts": dict(Counter(r for _, r, p in cs[0]["routes"])),
            "physical_experts": dict(Counter(p for _, r, p in cs[0]["routes"])),
            "stage_ms": {k: st.median(v) for k, v in stages.items()},
            "worker_ms_by_xcd": {
                k: np.median(v, axis=0).tolist() for k, v in workers.items()
            },
            "sum_layer_ms": {k: st.median(v) for k, v in phases.items()},
            "median_layer_merge_ready_to_start_us": {
                k: st.median(v) for k, v in waits.items()
            },
            "merge_dependency_counts": sorted(
                {l["merge_dependencies"] for c in cs for l in c["joins"]}
            ),
        }
    return result


def compare(x, hf):
    n = min(len(x), len(hf))
    mismatch = (x[:n].argmax(-1) != hf[:n].argmax(-1)).nonzero()
    first = 1 + int(mismatch[0, 0]) if len(mismatch) else None
    end = first or n
    a, b = x[:end].float(), hf[:end].float()
    return {
        "first_different_token": first,
        "same_input_steps": end,
        "hf_steps": len(hf),
        "relative_l2_on_same_input": ((a - b).norm(dim=1) / b.norm(dim=1)).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    root, out = args.root, args.output
    out.mkdir(parents=True, exist_ok=True)
    plain = load_file(root / "main/plain/logits.safetensors")
    hf = load_file(root / "reference/logits.safetensors")
    raw, summary, windows, workers = {}, {}, {}, {}
    for policy in POLICIES:
        f = root / "main" / policy
        r = json.loads((f / "result.json").read_bytes())
        scores = load_file(f / "logits.safetensors")
        assert all(torch.equal(plain[k], v) for k, v in scores.items())
        assert all(
            p["matches_archived_first8"] and len(p["samples"]) == 7
            for p in r["prompts"]
        )
        assert (
            all(v.shape == (32, 102400) for v in scores.values()) and len(scores) == 2
        )
        task_counts = r["task_counts"]
        for gang, ordinary_id, gang_id in [
            (r["gang_w13"], 170, 174),
            (r["gang_w2"], 171, 175),
        ]:
            assert (str(gang_id) in task_counts) == gang and (
                str(ordinary_id) in task_counts
            ) != gang
        raw[policy] = r
        graph = f / "permanent_output_dir/task_graph.json"
        summary[policy] = {
            "metrics": timings(r),
            "bitwise_equal_to_plain": True,
            "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
            "worker": worker_metadata(graph.parent),
        }
    if summary["plain"]["graph_sha256"] != summary["compiled"]["graph_sha256"]:
        raise ValueError("compiled control changed task graph")
    for group, policies in [("trace", POLICIES), ("row1", ("compiled", "both"))]:
        for policy in policies:
            f = root / group / policy
            k = policy if group == "trace" else "row1-" + policy
            caps, ex = profile(
                f, metadata=task_metadata, stages=STAGES, layers=28, first_moe=1
            )
            joins(f, caps)
            windows[k], workers[k] = caps, ex
            r = json.loads((f / "result.json").read_bytes())
            scores = load_file(f / "logits.safetensors")
            equal = [
                torch.equal(scores[key], v[: len(scores[key])])
                for key, v in plain.items()
            ]
            if group == "trace" and not all(equal):
                raise ValueError("worker probe changed predictions")
            summary.setdefault(k, {}).update(
                profile=summarize(caps), trace_equal_to_plain=equal
            )
    for src, key in [("main/plain", "fleet"), ("reference", "transformers")]:
        (out / f"{key}-logits.safetensors.xz").write_bytes(
            lzma.compress((root / src / "logits.safetensors").read_bytes())
        )
    write(out / "timing.json", raw)
    write(out / "summary.json", summary)
    write(
        out / "reference.json",
        {
            "generation": json.loads((root / "reference/generation.json").read_bytes()),
            "comparisons": [
                compare(plain[f"prompt{i}"], hf[f"free{i}"]) for i in range(2)
            ],
        },
    )
    write(out / "xcd-windows.json.xz", windows)
    write(out / "layer21-workers.json.xz", workers)
    with tarfile.open(out / "worker-traces.tar.gz", "w:gz", compresslevel=5) as tar:
        for group in ("trace", "row1"):
            for folder in sorted((root / group).iterdir()):
                files = sorted(folder.glob("trace-*.npz"))
                files += [folder / "permanent_output_dir/task_graph.json"]
                for file in files:
                    tar.add(file, arcname=str(file.relative_to(root)))


if __name__ == "__main__":
    main()
