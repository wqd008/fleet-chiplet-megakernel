"""Benchmark concurrently decoded requests with independent KV pages on MI300X."""
import argparse
import hashlib
import json
import lzma
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load, save_file
from transformers import AutoTokenizer

from benchmark import Clock, POLICIES, ROOT, digest


def measure(model, prompts, steps, gen, forced=None):
    batch = len(prompts)
    print("Running warmup and seven timed batches", flush=True)
    for _ in range(2):
        model.generate_batch(prompts, steps, forced=forced, collect_logits=False)
    samples = []
    prefix_tokens = sum(len(prompt) - 1 for prompt in prompts)
    prefix_launches = (prefix_tokens + model.chunk_size - 1) // model.chunk_size + 1
    for _ in range(7):
        timer = Clock(prefix_launches + steps - 1)
        start = time.perf_counter_ns()
        actual, _ = model.generate_batch(prompts, steps, forced=forced, collect_logits=False, observer=timer)
        torch.cuda.synchronize()
        wall = (time.perf_counter_ns() - start) / 1e6
        if gen != actual or timer.idx != prefix_launches + steps - 1:
            raise ValueError("timed request or launch count differs")
        ms = timer.elapsed()
        samples.append(dict(wall_ms=wall, prefill_ms=sum(ms[:prefix_launches]),
                            decode_ms_per_step=statistics.mean(ms[prefix_launches:]),
                            new_tokens_per_s=batch * steps * 1000 / wall, launch_ms=ms))
    return prefix_launches, samples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("model", choices=("mixtral", "deepseek"))
    parser.add_argument("batch", type=int)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("--timing-prefix", type=Path, help="replay the batched plain run as common histories for all policies")
    args = parser.parse_args()
    batch = args.batch
    if batch < 2 or batch % 2:
        parser.error("this balanced two-prompt workload needs a positive even batch")
    support, w13, w2 = POLICIES[args.policy]
    os.environ["USE_GANG"] = str(int(support))
    sys.path.insert(0, str(ROOT / "demo" / args.model))
    from generate import DEFAULT_PROMPTS
    if args.model == "mixtral":
        from decoder import FleetMixtral as Decoder
        tag, hf_prefix = "Mixtral", "prompt"
    else:
        from decoder import FleetDeepSeek as Decoder
        tag, hf_prefix = "DeepSeekMoE", "free"
    archive = ROOT / f"docs/results/2026-11-29-MI300X-{tag}-gang-profiling"
    hf = load(lzma.decompress((archive / "transformers-logits.safetensors.xz").read_bytes()))
    single = load(lzma.decompress((archive / "fleet-logits.safetensors.xz").read_bytes()))
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    ids = [tokenizer.encode(t) for t in DEFAULT_PROMPTS]
    archived_prompts = json.loads((archive / "timing.json").read_text())["plain"]["prompts"]
    if ids != [record["ids"] for record in archived_prompts]:
        raise ValueError("tokenizer differs from the single-request archive")
    order = [i % 2 for i in range(batch)]
    prompts = [ids[j] for j in order]
    steps, checked = 32, 8
    hf_scores = [hf[hf_prefix + str(i)][:checked] for i in range(2)]
    forced = [hf_scores[j].argmax(-1).tolist() for j in order]
    model = Decoder(args.checkpoint, max(map(len, ids)) + steps, 8, batch,
                    batch_size=batch, gang_w2=w2, gang_w13=w13)
    if args.timing_prefix is not None:
        baseline = json.loads(args.timing_prefix.read_text())
        if (baseline["policy"], baseline["model"], baseline["batch"], baseline["prompt_ids"],
                baseline["slot_order"], baseline["steps"]) != ("plain", args.model, batch, ids, order, steps):
            raise ValueError("the timing prefix must be this workload's full plain run")
        replay = baseline["generated"]
        predicted, replay_scores = model.generate_batch(prompts, steps, forced=replay)
        if not replay_scores.isfinite().all() or replay_scores.argmax(-1).T.tolist() != predicted:
            raise ValueError("invalid common-prefix scores")
        replay_tensors, keys = {}, []
        for i in range(batch):
            value = replay_scores[:, i].contiguous()
            key = digest(value)
            keys.append(key)
            replay_tensors.setdefault(key, value)
        save_file(replay_tensors, "scores.safetensors")
        launches, samples = measure(model, prompts, steps, predicted, forced=replay)
        graph = Path("permanent_output_dir/task_graph.json")
        with graph.open("rb") as f:
            graph_hash = hashlib.file_digest(f, "sha256").hexdigest()
        result = dict(model=args.model, policy=args.policy, batch=batch,
                      graph_sha256=graph_hash, prompt_ids=ids, slot_order=order,
                      steps=steps, warmups=2, prefill_launches=launches, generated=predicted,
                      forced=replay, row_keys=keys, samples=samples)
        Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Completed common-prefix timing", args.model, batch, args.policy, flush=True)
        return
    print("Running batched validation", flush=True)
    gen, scores = model.generate_batch(prompts, steps)
    fixed_ids, fixed = model.generate_batch(prompts, checked, forced=forced)
    saved, row_keys, comparisons = {}, {}, []
    for key, data, generated in (("free", scores, gen), ("fixed", fixed, fixed_ids)):
        if (not data.isfinite().all() or data.argmax(-1).T.tolist() != generated):
            raise ValueError(f"invalid {key} scores or argmax")
        keys = []
        for slot in range(batch):
            row = data[:, slot].contiguous()
            hashed = digest(row)
            keys.append(hashed)
            if hashed not in saved:
                saved[hashed] = row
        row_keys[key] = keys
    for i, j in enumerate(order):
        x, y = fixed[:, i].float(), hf_scores[j].float()
        diff = (x - y).abs()
        l2 = diff.norm(dim=-1) / y.norm(dim=-1)
        peak = diff.amax(dim=-1) / y.abs().amax(dim=-1)
        baseline = single[f"prompt{j}"]
        comparisons.append(dict(
            hf_relative_l2=l2.tolist(), hf_relative_peak=peak.tolist(),
            hf_fixed_greedy=fixed_ids[i], hf_reference_ids=forced[i],
            free_vs_single_id_equal=gen[i] == baseline.argmax(-1).tolist(),
            free_vs_single_logits_equal=torch.equal(scores[:, i], baseline),
        ))
    save_file(saved, "scores.safetensors")
    # Change which prompt occupies each physical request slot without rebuilding.
    swapped, swapped_scores = model.generate_batch(prompts[::-1], checked, forced=forced[::-1])
    swap_equal = [torch.equal(swapped_scores[:, batch - i - 1], fixed[:, i]) for i in range(batch)]
    if swapped[::-1] != fixed_ids or not all(swap_equal):
        # Keep exact differences for assessing possible batch reordering effects.
        swap_max = float((swapped_scores.flip([1]).float() - fixed.float()).abs().max())
    else:
        swap_max = 0.0
    prefix_launches, samples = measure(model, prompts, steps, gen)
    graph = Path("permanent_output_dir/task_graph.json")
    with graph.open("rb") as f:
        graph_sha = hashlib.file_digest(f, "sha256").hexdigest()
    tasks = Counter(t["task_type"] for t in json.loads(graph.read_bytes())["all_tasks"])
    for enabled, ordinary, gang in [(w13, 170, 174), (w2, 171, 175)]:
        if bool(tasks[gang]) != enabled or bool(tasks[ordinary]) == enabled:
            raise ValueError("unexpected expert tasks")
    result = dict(model=args.model, policy=args.policy, batch=batch, steps=steps,
                  page_size=8, capacity=model.capacity, pages=model.num_pages,
                  token_budget=model.chunk_size, layers=model.config.num_hidden_layers,
                  gpu=torch.cuda.get_device_name(), hip=torch.version.hip, torch=str(torch.__version__),
                  prompts=DEFAULT_PROMPTS, prompt_ids=ids, slot_order=order, generated=gen,
                  supports_gang=support, gang_w13=w13, gang_w2=w2, graph_sha256=graph_sha,
                  task_counts=tasks, warmups=2, prefill_launches=prefix_launches,
                  slot_permutation_bitwise=swap_equal, slot_permutation_max_abs=swap_max,
                  row_keys=row_keys, comparisons=comparisons, samples=samples)
    Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Complete", args.model, batch, args.policy, flush=True)


if __name__ == "__main__":
    main()
