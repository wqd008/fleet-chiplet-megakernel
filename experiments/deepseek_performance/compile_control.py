"""Isolate the worker and scheduler parts of gang support on the ordinary task graph."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file
import torch

COMMON = Path(__file__).resolve().parents[1] / "mixtral_performance"
sys.path.insert(0, str(COMMON))
from analyze import timings, worker_metadata, write
from check_barriers import worker_assembly


def prepare(root, out, keep):
    shutil.copytree(root / "include", out / "include", dirs_exist_ok=True)
    if not (out / "deps").exists():
        (out / "deps").symlink_to((root / "deps").resolve(), target_is_directory=True)
    path = out / "include/mirage/persistent_kernel/persistent_kernel.cuh"
    source = path.read_text()
    a = source.index("__device__ __forceinline__ void execute_worker(")
    b = source.index("__device__ __forceinline__ void execute_scheduler(")
    c = source.index("__global__ void scheduler_kernel(", b)
    lo, hi = (a, b) if keep == "scheduler" else (b, c)
    section = source[lo:hi]
    if section.count("MPK_ENABLE_GANG_TASKS") < 3:
        raise ValueError("expected gang support in the selected function")
    path.write_text(
        source[:lo]
        + section.replace("MPK_ENABLE_GANG_TASKS", "FLEET_DISABLED_GANG_PATH")
        + source[hi:]
    )


def compare(root):
    results, assemblies = {}, {}
    baseline = load_file(root / "main/plain/logits.safetensors")
    graph_digest = None
    for name, folder in [
        ("plain", root / "main/plain"),
        ("compiled", root / "main/compiled"),
        ("worker", root / "control/worker"),
        ("scheduler", root / "control/scheduler"),
    ]:
        r = json.loads((folder / "result.json").read_bytes())
        scores = load_file(folder / "logits.safetensors")
        if not all(torch.equal(scores[k], baseline[k]) for k in baseline):
            raise ValueError("compile control changed model outputs")
        jit = folder / "permanent_output_dir"
        checksum = hashlib.sha256((jit / "task_graph.json").read_bytes()).hexdigest()
        if graph_digest is not None and checksum != graph_digest:
            raise ValueError("compile control changed the ordinary task graph")
        graph_digest = checksum
        meta = worker_metadata(jit)
        _, assemblies[name] = worker_assembly(next(jit.glob("*gfx942")))
        results[name] = {
            "metrics": timings(r),
            "graph_sha256": checksum,
            "worker": meta,
        }
        if name in ("worker", "scheduler"):
            results[name]["timing_record"] = r
    for name in results:
        results[name]["worker_isa_equal_to"] = [
            k for k in assemblies if assemblies[k] == assemblies[name]
        ]
    write(root / "evidence/compile-controls.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("keep", choices=("worker", "scheduler"))
    sub.add_parser("compare").add_argument("root", type=Path)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.out, args.keep)
    else:
        compare(args.root)
