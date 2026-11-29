"""Measure the full, single-request MoE decoder on one MI300X."""

import argparse
import hashlib
import json
import lzma
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load, save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


# (compile gang support, W13 gang task, W2 gang task)
POLICIES = {
    "plain": (False, False, False),
    "compiled": (True, False, False),
    "w13": (True, True, False),
    "w2": (True, False, True),
    "both": (True, True, True),
}


class Clock:
    def __init__(self, launches):
        self.pairs = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(launches)
        ]
        self.idx = 0
        # Materialize the events outside the measured request.
        for pair in self.pairs:
            for event in pair:
                event.record()
        torch.cuda.synchronize()

    def before(self, position, count):
        self.pairs[self.idx][0].record()

    def after(self, position, count):
        self.pairs[self.idx][1].record()
        self.idx += 1

    def elapsed(self):
        return [a.elapsed_time(b) for a, b in self.pairs[: self.idx]]


def digest(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--model", choices=("mixtral", "deepseek"), default="mixtral")
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument(
        "--timeline",
        action="store_true",
        help="requires a JIT include tree from prepare_trace.py",
    )
    p.add_argument(
        "--single-row-trace",
        action="store_true",
        help="trace a graph specialized to one physical row, including tokenwise prefill",
    )
    p.add_argument(
        "--barriers", action="store_true", help="use the scheduler-only JIT tree"
    )
    args = p.parse_args()
    if args.barriers and args.timeline:
        p.error("choose one capture type")
    if args.single_row_trace and not args.timeline:
        p.error("--single-row-trace requires --timeline")
    if args.steps < 8 or args.repeats < 1 or args.warmup < 1:
        p.error("need at least 8 predictions, one warmup and one repeat")
    support, w13, w2 = POLICIES[args.policy]
    os.environ["USE_GANG"] = str(int(support))
    sys.path.insert(0, str(ROOT / "demo" / args.model))
    from generate import DEFAULT_PROMPTS

    if args.model == "deepseek":
        from decoder import FleetDeepSeek as Decoder

        archive = ROOT / "docs/results/2026-11-29-MI300X-DeepSeekMoE-decoder"
        keys = json.loads((archive / "results.json").read_text())["tensor_keys"][
            "ordinary"
        ]
        ref = load(lzma.decompress((archive / "logits.safetensors.xz").read_bytes()))
        archived = [ref[keys[f"free{i}"]] for i in range(len(DEFAULT_PROMPTS))]
    else:
        from decoder import FleetMixtral as Decoder

        archive = ROOT / "experiments/results/mi300x_mixtral_step8/fleet.safetensors.xz"
        ref = load(lzma.decompress(archive.read_bytes()))
        archived = [ref[f"prompt{i}"] for i in range(len(DEFAULT_PROMPTS))]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    ids = [tokenizer.encode(t) for t in DEFAULT_PROMPTS]
    chunk = 1 if args.single_row_trace else max(map(len, ids))
    model = Decoder(
        args.checkpoint,
        max(map(len, ids)) + args.steps,
        8,
        chunk,
        gang_w2=w2,
        gang_w13=w13,
    )
    records = []
    full = {}
    for i, prompt in enumerate(ids):
        gen, scores = model.generate(prompt, args.steps, None)
        assert scores.isfinite().all() and scores.argmax(-1).tolist() == gen
        name = f"prompt{i}"
        full[name] = scores
        old = archived[i]
        records.append(
            {
                "text": DEFAULT_PROMPTS[i],
                "ids": prompt,
                "generated": gen,
                "logits_sha256": digest(scores),
                "matches_archived_first8": torch.equal(scores[: len(old)], old),
            }
        )
    save_file(full, "logits.safetensors")
    if args.barriers or args.timeline:
        from trace_capture import Capture

        if args.barriers:
            from barriers import BarrierCapture

            capture = BarrierCapture(args.model)
        else:
            capture = Capture(
                model.mpk.num_workers,
                {len(ids[1]) + 7: 8} if args.single_row_trace else {1: 1, 8: 8},
            )
        for trial in range(3):
            capture.reset(trial)
            gen, scores = model.generate(ids[1], 8, None, observer=capture)
            if gen != records[1]["generated"][:8] or not torch.equal(
                scores, full["prompt1"][:8]
            ):
                raise ValueError("instrumented logits changed")
    else:
        for _ in range(args.warmup):
            for prompt in ids:
                model.generate(prompt, args.steps, None, collect_logits=False)
        for repeat in range(args.repeats):
            for i in [0, 1] if repeat % 2 == 0 else [1, 0]:
                timer = Clock(args.steps)
                start = time.perf_counter_ns()
                gen, _ = model.generate(
                    ids[i], args.steps, None, collect_logits=False, observer=timer
                )
                torch.cuda.synchronize()
                wall = (time.perf_counter_ns() - start) / 1e6
                assert gen == records[i]["generated"] and timer.idx == args.steps
                records[i].setdefault("samples", []).append(
                    {"wall_ms": wall, "launch_ms": timer.elapsed()}
                )
    graph = json.loads(Path("permanent_output_dir/task_graph.json").read_text())
    task_types = Counter(t["task_type"] for t in graph["all_tasks"])
    props = torch.cuda.get_device_properties(0)
    result = {
        "model": args.model,
        "policy": args.policy,
        "gang_support": support,
        "gang_w13": w13,
        "gang_w2": w2,
        "checkpoint": args.checkpoint.name,
        "device": props.name,
        "arch": props.gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "steps": args.steps,
        "chunk": chunk,
        "page_size": 8,
        "warmups": 0 if (args.timeline or args.barriers) else args.warmup,
        "timeline": args.timeline,
        "task_counts": task_types,
        "prompts": records,
    }
    Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "completed",
        args.policy,
        [(r["matches_archived_first8"], r["logits_sha256"][:10]) for r in records],
        flush=True,
    )


if __name__ == "__main__":
    main()
