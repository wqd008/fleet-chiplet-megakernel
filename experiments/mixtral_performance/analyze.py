"""Summarize plain timing and independent XCD-tagged worker measurements."""

import argparse
import hashlib
import json
import lzma
import re
import statistics as st
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

POLICIES = ("plain", "compiled", "w13", "w2", "both")
STAGES = (
    "embed",
    "norm1",
    "qkv",
    "attention",
    "o_proj_residual",
    "norm2",
    "gate",
    "router",
    "w13",
    "silu",
    "w2",
    "combine",
    "final_norm",
    "lm_head",
    "argmax_a",
    "argmax_b",
)
DEST = {
    "embedding": "embed",
    "qkv": "qkv",
    "attention": "attention",
    "post_attention": "o_proj_residual",
    "gate_logits": "gate",
    "route_weights": "router",
    "gate_up": "w13",
    "activated": "silu",
    "down": "w2",
    "combined": "combine",
    "vocab_logits": "lm_head",
    "argmax_values": "argmax_a",
    "next_id": "argmax_b",
}


def write(path, data):
    style = {"separators": (",", ":")} if path.suffix == ".xz" else {"indent": 2}
    content = (json.dumps(data, allow_nan=False, **style) + "\n").encode()
    path.write_bytes(lzma.compress(content) if path.suffix == ".xz" else content)


def task_metadata(path):
    tasks = json.loads(path.read_text())["all_tasks"]
    meta = []
    layer = -1
    for t in tasks:
        dest = (t["outputs"] or [{}])[0].get("base_ptr", "")
        if dest == "norm":
            w = t["inputs"][1]["base_ptr"]
            if w == "model_norm_weight":
                layer = 32
                stage = "final_norm"
            else:
                match = re.fullmatch(
                    r"model_layers_(\d+)_(input|post_attention)_layernorm_weight", w
                )
                layer = int(match[1])
                stage = "norm1" if match[2] == "input" else "norm2"
        else:
            stage = DEST.get(dest)
            if dest and not stage:
                raise ValueError(dest)
        meta.append(
            (
                (layer + 1) * len(STAGES) + STAGES.index(stage) if stage else -1,
                t["task_type"],
            )
        )
    return np.asarray(meta)


def worker_metadata(folder):
    obj = Path("/opt/rocm/llvm/bin")
    so = next(folder.glob("*.so"))
    subprocess.run(
        [obj / "llvm-objdump", "--offloading", so.name],
        cwd=folder,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    gpu = next(folder.glob("*gfx942"))
    notes = subprocess.check_output([obj / "llvm-readelf", "-n", gpu], text=True)
    chunk = next(
        c
        for c in notes.split("  - .agpr_count:")
        if re.search(r"\.name:\s+_Z13worker_kernel", c)
    )
    return {
        k: int(re.search(r"\." + k + r":\s+(\d+)", chunk)[1])
        for k in (
            "group_segment_fixed_size",
            "private_segment_fixed_size",
            "sgpr_count",
            "vgpr_count",
            "sgpr_spill_count",
            "vgpr_spill_count",
        )
    }


def timings(r):
    rows = []
    for pair in zip(*(p["samples"] for p in r["prompts"]), strict=True):
        pre = [p["launch_ms"][0] for p in pair]
        decode = [v for p in pair for v in p["launch_ms"][1:]]
        rows.append(
            {
                "prefill_ms": st.mean(pre),
                "tpot_ms": st.mean(decode),
                "new_tokens_s": 1000
                * r["steps"]
                * len(pair)
                / sum(p["wall_ms"] for p in pair),
            }
        )
    result = {}
    for metric in rows[0]:
        values = [r[metric] for r in rows]
        result[metric] = {
            "median": st.median(values),
            "min": min(values),
            "max": max(values),
            "samples": values,
        }
    return result


def profile(folder, *, metadata=task_metadata, stages=STAGES, layers=32, first_moe=0):
    meta = metadata(folder / "permanent_output_dir/task_graph.json")
    profiles = []
    example = []
    for p in sorted(folder.glob("trace-*.npz")):
        _, trial, step = p.stem.split("-")
        with np.load(p) as d:
            ids = d["task"]
            worker = d["worker"]
            xcd = d["xcd"]
            kind = d["kind"]
            if not np.array_equal(kind, meta[ids, 1]):
                raise ValueError("captured task differs from compiled graph")
            keep = meta[ids, 0] >= 0
            w, x, ids = worker[keep], xcd[keep], ids[keep]
            unique_descriptors = len(np.unique(ids))
            graph_descriptors = int((meta[:, 0] >= 0).sum())
            if unique_descriptors != graph_descriptors:
                raise ValueError(
                    f"trace covers {unique_descriptors}/{graph_descriptors} graph descriptors"
                )
            g = meta[ids, 0]
            a = (d["begin"][keep] - d["begin"][keep].min()) * float(d["ns_tick"]) / 1000
            b = a + (d["end"][keep] - d["begin"][keep]) * float(d["ns_tick"]) / 1000
            masks = d["route_masks"][keep]
            routes = []
            for i in np.flatnonzero(masks):
                layer = g[i] // len(stages) - 1
                routes.append([int(layer), int(masks[i]) & 255, int(masks[i]) >> 8])
            if sorted(z[0] for z in routes) != list(range(first_moe, layers)):
                raise ValueError("missing router records")
            # Per-layer, per-stage, per-physical-XCD intervals. Keep XCD span and
            # sum of worker execution time separately; dependency-queue waits are excluded.
            group = g * 8 + x
            size = (layers + 2) * len(stages) * 8
            lo = np.full(size, np.inf)
            hi = np.zeros(size)
            np.minimum.at(lo, group, a)
            np.maximum.at(hi, group, b)
            work = np.bincount(group, weights=b - a, minlength=size)
            n = np.bincount(group, minlength=size)
            idx = np.flatnonzero(n)
            rows = [
                [
                    int(j // 8 // len(stages) - 1),
                    stages[j // 8 % len(stages)],
                    int(j % 8),
                    round(lo[j], 3),
                    round(hi[j], 3),
                    round(work[j], 3),
                    int(n[j]),
                ]
                for j in idx
            ]
            profiles.append(
                {
                    "unique_descriptors": unique_descriptors,
                    "trial": int(trial),
                    "step": int(step),
                    "rows": int(d["valid_rows"]),
                    "position": int(d["position"]),
                    "ns_tick": float(d["ns_tick"]),
                    "span_us": round(float(b.max()), 3),
                    "workers_per_xcd": [len(np.unique(w[x == j])) for j in range(8)],
                    "routes": sorted(routes),
                    "intervals": rows,
                }
            )
            if trial == "0":
                sel = np.flatnonzero(g // len(stages) - 1 == 21)
                origin = a[sel].min()
                example.append(
                    {
                        "step": int(step),
                        "layer": 21,
                        "workers": [
                            [
                                int(w[i]),
                                int(x[i]),
                                stages[g[i] % len(stages)],
                                int(ids[i]),
                                round(a[i] - origin, 3),
                                round(b[i] - origin, 3),
                            ]
                            for i in sel
                        ],
                    }
                )
    return profiles, example


def profile_stats(profiles):
    result = {}
    for step in sorted({r["step"] for r in profiles}):
        matching = [r for r in profiles if r["step"] == step]
        if len(matching) != 3:
            raise ValueError("expected three independent captures")
        stage_totals = defaultdict(list)
        worker_totals = defaultdict(list)
        for r in matching:
            limits = defaultdict(list)
            for layer, stage, x, a, b, worker_us, n in r["intervals"]:
                limits[(layer, stage)].append((a, b, worker_us))
            for stage in STAGES:
                subset = [v for (l, op), v in limits.items() if op == stage]
                stage_totals[stage].append(
                    sum(
                        max(b for a, b, w in v) - min(a for a, b, w in v)
                        for v in subset
                    )
                    / 1000
                )
                worker_totals[stage].append(
                    [
                        sum(
                            row[5]
                            for row in r["intervals"]
                            if row[1] == stage and row[2] == x
                        )
                        / 1000
                        for x in range(8)
                    ]
                )
        ref = matching[0]["routes"]
        if not all(r["routes"] == ref for r in matching):
            raise ValueError("routing changed between captures")
        result[step] = {
            "stage_ms": {k: st.median(v) for k, v in stage_totals.items()},
            "w13_worker_ms_by_xcd": np.median(worker_totals["w13"], axis=0).tolist(),
            "w2_worker_ms_by_xcd": np.median(worker_totals["w2"], axis=0).tolist(),
            "span_ms": st.median(r["span_us"] for r in matching) / 1000,
            "active_real": dict(Counter(a.bit_count() for _, a, b in ref)),
            "active_physical": dict(Counter(b.bit_count() for _, a, b in ref)),
            "layer21_masks": ref[21][1:],
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run = args.root.resolve()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    raw = {}
    summary = {}
    envelopes = {}
    workers = {}
    ref = load_file(run / "reference/logits.safetensors")
    plain = load_file(run / "main/plain/logits.safetensors")
    for name in POLICIES:
        folder = run / "main" / name
        r = json.loads((folder / "result.json").read_text())
        data = load_file(folder / "logits.safetensors")
        comparisons = []
        for i, record in enumerate(r["prompts"]):
            key = f"prompt{i}"
            x = data[key]
            y = ref[key]
            n = min(len(x), len(y))
            mismatch = (x[:n].argmax(-1) != y[:n].argmax(-1)).nonzero()
            same_prefix = int(mismatch[0]) + 1 if len(mismatch) else n
            rel = (
                (x[:same_prefix].float() - y[:same_prefix]).norm(dim=1)
                / y[:same_prefix].norm(dim=1)
            ).tolist()
            comparisons.append(
                {
                    "same_as_plain": torch.equal(x, plain[key]),
                    "first_different_hf_token": same_prefix if len(mismatch) else None,
                    "hf_steps": len(y),
                    "matched_prefix_steps_compared": same_prefix,
                    "relative_l2": rel,
                    "archived_first8_equal": record["matches_archived_first8"],
                }
            )
        with (folder / "permanent_output_dir/task_graph.json").open("rb") as f:
            graph_digest = hashlib.file_digest(f, "sha256").hexdigest()
        summary[name] = {
            "metrics": timings(r),
            "correctness": comparisons,
            "worker": worker_metadata(folder / "permanent_output_dir"),
            "graph_sha256": graph_digest,
            "task_counts": r["task_counts"],
        }
        raw[name] = r
    for group, names in (("trace", POLICIES), ("row1", ("compiled", "both"))):
        for name in names:
            folder = run / group / name
            p, e = profile(folder)
            key = name if group == "trace" else "row1-" + name
            envelopes[key] = p
            workers[key] = e
            record = json.loads((folder / "result.json").read_text())
            info = summary.setdefault(key, {})
            info["profile"] = profile_stats(p)
            info["profile_logits_sha256"] = [
                r["logits_sha256"] for r in record["prompts"]
            ]
            info["profile_archived_first8_equal"] = [
                r["matches_archived_first8"] for r in record["prompts"]
            ]
            if group == "trace" and info["profile_logits_sha256"] != [
                p["logits_sha256"] for p in raw[name]["prompts"]
            ]:
                raise ValueError("probe changed the output")
    for name, folder in (
        ("fleet", run / "main/plain"),
        ("transformers", run / "reference"),
    ):
        target = out / f"{name}-logits.safetensors.xz"
        target.write_bytes(
            lzma.compress((folder / "logits.safetensors").read_bytes(), preset=6)
        )
    write(
        out / "reference-generation.json",
        json.loads((run / "reference/generation.json").read_text()),
    )
    write(out / "timing.json", raw)
    write(out / "summary.json", summary)
    write(out / "xcd-windows.json.xz", envelopes)
    write(out / "layer21-workers.json.xz", workers)
    print("analyzed", list(summary))


if __name__ == "__main__":
    main()
