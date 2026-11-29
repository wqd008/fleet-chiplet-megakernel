"""Verify full-vocabulary DeepSeekMoE logits under free and reference-prefix decoding."""

import argparse
import json
import lzma
from collections import Counter
from itertools import groupby
from pathlib import Path

import torch
from check_mi300x_mixtral_generation import PEAK_FRACTION_LIMIT, RELATIVE_L2_LIMIT, sha
from safetensors.torch import load_file, save


def errors(actual, ref):
    x, y = actual.float(), ref.float()
    delta = x - y
    rel = (delta.norm() / y.norm()).item()
    peak = (delta.abs().max() / y.abs().max()).item()
    return {
        "relative_l2": rel,
        "peak_fraction": peak,
        "max_abs": delta.abs().max().item(),
        "logits_pass": rel <= RELATIVE_L2_LIMIT and peak <= PEAK_FRACTION_LIMIT,
        "fleet_id": int(x.argmax()),
        "reference_id": int(y.argmax()),
    }


def analyze(root, out):
    modes = ("transformers", "ordinary", "gang")
    runs = {m: json.loads((root / m / "generation.json").read_text()) for m in modes}
    scores = {m: load_file(root / m / "logits.safetensors") for m in modes}
    ref = runs["transformers"]
    fields = ("checkpoint", "num_layers", "vocabulary", "max_new_tokens")
    if (ref["num_layers"], ref["vocabulary"]) != (28, 102400) or len(
        {tuple(r["prompt_ids"]) for r in ref["prompts"]}
    ) < 2:
        raise ValueError("expected complete DeepSeekMoE and two distinct prompts")
    report = {
        "runs": runs,
        "limits": {
            "relative_l2": RELATIVE_L2_LIMIT,
            "peak_fraction": PEAK_FRACTION_LIMIT,
        },
        "comparisons": {},
        "between_w2": [],
        "graphs": {},
        "tensor_keys": {},
    }
    archive = {}
    for m in modes:
        run = runs[m]
        if any(run[k] != ref[k] for k in fields) or len(run["prompts"]) != len(
            ref["prompts"]
        ):
            raise ValueError("incompatible models or prompts")
        report["tensor_keys"][m] = {}
        for k, t in scores[m].items():
            if t.ndim != 2 or t.size(1) != 102400 or not t.isfinite().all():
                raise ValueError("invalid logits")
            digest = sha(t)
            report["tensor_keys"][m][k] = digest
            archive[digest] = t
        if m == "transformers":
            continue
        graph = json.loads(
            (root / m / "permanent_output_dir/task_graph.json").read_text()
        )
        kinds = [t["task_type"] for t in graph["all_tasks"]]
        counts = Counter(kinds)
        if (
            counts[172] != 27
            or counts[175 if m == "gang" else 171] != 27 * (8 if m == "gang" else 256)
            or counts[171 if m == "gang" else 175]
        ):
            raise ValueError("wrong routed layers or W2 task types")
        report["graphs"][m] = {
            "task_counts": counts,
            "task_type_groups": [[k, len(list(v))] for k, v in groupby(kinds)],
        }
        comparisons = []
        for i, (f, r) in enumerate(zip(run["prompts"], ref["prompts"], strict=True)):
            if f["prompt_ids"] != r["prompt_ids"]:
                raise ValueError("different tokenization")
            a = scores[m][f"free{i}"]
            y = scores["transformers"][f"free{i}"]
            fixed = scores[m][f"fixed{i}"]
            ids, reference = f["generated_ids"], r["generated_ids"]
            if (
                fixed.shape != y.shape
                or a.argmax(-1).tolist() != ids
                or y.argmax(-1).tolist() != reference
                or min(len(ids), len(reference)) < 2
            ):
                raise ValueError("invalid greedy or fixed-prefix run")
            same = 0
            for x, z in zip(ids, reference):
                if x != z:
                    break
                same += 1
            n = min(same + 1, len(ids), len(reference))
            if not torch.equal(a[:n], fixed[:n]):
                raise ValueError("non-repeatable same-prefix logits")
            comparisons.append(
                {
                    "prompt": i,
                    "matching_greedy_prefix": same,
                    "greedy_equal": ids == reference,
                    "fixed_steps": [
                        errors(v, w) for v, w in zip(fixed, y, strict=True)
                    ],
                }
            )
        report["comparisons"][m] = comparisons
    for i, r in enumerate(ref["prompts"]):
        a, b = [scores[m][f"fixed{i}"] for m in ("ordinary", "gang")]
        report["between_w2"].append(
            {
                "prompt": i,
                "bitwise_equal": torch.equal(a, b),
                "different_elements": int((a != b).sum()),
                "elements": a.numel(),
                "max_abs": (a.float() - b.float()).abs().max().item(),
                "free_ids_equal": runs["ordinary"]["prompts"][i]["generated_ids"]
                == runs["gang"]["prompts"][i]["generated_ids"],
            }
        )
    report["pass_all"] = all(
        c["greedy_equal"] and all(s["logits_pass"] for s in c["fixed_steps"])
        for cs in report["comparisons"].values()
        for c in cs
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (out / "logits.safetensors.xz").write_bytes(lzma.compress(save(archive)))
    for m, cs in report["comparisons"].items():
        for c in cs:
            print(
                m,
                c["prompt"],
                c["matching_greedy_prefix"],
                [
                    (i + 1, round(s["relative_l2"], 4), round(s["peak_fraction"], 4))
                    for i, s in enumerate(c["fixed_steps"])
                    if not s["logits_pass"]
                ],
            )
    return report["pass_all"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if analyze(args.root, args.output) else 1)
