"""Summarize concurrent-MoE runs and deduplicate full-vocabulary BF16 evidence."""
import argparse
import json
import lzma
import statistics
from pathlib import Path

import torch
from safetensors.torch import load, load_file, save
from benchmark import POLICIES, ROOT, digest


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_and_summarize(folder, model, batch, policy, plain, tensors):
    result = json.loads((folder / "result.json").read_text())
    if (result["model"], result["batch"], result["policy"]) != (model, batch, policy):
        raise ValueError(f"incorrect experiment in {folder}")
    if (result["slot_order"], result["prompt_ids"]) != (plain["slot_order"], plain["prompt_ids"]):
        raise ValueError("workload mismatch")
    data = load_file(folder / "scores.safetensors")
    keys = result["row_keys"]
    if set(data) != set(keys["free"] + keys["fixed"]):
        raise ValueError("incomplete score archive")
    for key, tensor in data.items():
        if digest(tensor) != key:
            raise ValueError("score fingerprint mismatch")
        tensors.setdefault(key, tensor)
    comp = result["comparisons"]
    limits = [(a <= 0.03 and b <= 0.06) for row in comp
              for a, b in zip(row["hf_relative_l2"], row["hf_relative_peak"], strict=True)]
    changed = {}
    for mode in keys:
        pairs = set(zip(keys[mode], plain["row_keys"][mode], strict=True))
        max_abs, max_rel = 0.0, 0.0
        for a, b in pairs:
            if a == b:
                continue
            x, y = tensors[a].float(), tensors[b].float()
            err = x - y
            max_abs = max(max_abs, err.abs().max().item())
            max_rel = max(max_rel, (err.norm(dim=-1) / y.norm(dim=-1)).max().item())
        changed[mode] = dict(bitwise=all(a == b for a, b in pairs),
                             max_abs=max_abs, max_step_relative_l2=max_rel)
    samples = result["samples"]
    if (len(samples) != 7 or result["warmups"] != 2 or len(limits) != batch * 8
            or len(result["generated"]) != batch or any(len(g) != 32 for g in result["generated"])):
        raise ValueError("incomplete batch")
    return dict(
        metrics={k: statistics.median(r[k] for r in samples)
                 for k in ("prefill_ms", "decode_ms_per_step", "new_tokens_per_s")},
        decode_range_ms=[min(r["decode_ms_per_step"] for r in samples),
                         max(r["decode_ms_per_step"] for r in samples)],
        hf_fixed_passed=sum(limits), hf_fixed_total=len(limits),
        hf_max_l2=max(max(r["hf_relative_l2"]) for r in comp),
        hf_max_peak=max(max(r["hf_relative_peak"]) for r in comp),
        fixed_top1_matches=sum(a == b for r in comp for a, b in
                               zip(r["hf_fixed_greedy"], r["hf_reference_ids"], strict=True)),
        same_as_plain=changed, greedy_equal_to_plain=result["generated"] == plain["generated"],
        slot_permutation_bitwise=all(result["slot_permutation_bitwise"]),
        slot_permutation_max_abs=result["slot_permutation_max_abs"],
        free_requests_matching_single_ids=sum(r["free_vs_single_id_equal"] for r in comp),
        graph_sha256=result["graph_sha256"], task_counts=result["task_counts"],
    )



def free_prefixes(plain, tensors, model):
    """Compare each unique prompt on its common free-running history through the first disagreement."""
    tag = "Mixtral" if model == "mixtral" else "DeepSeekMoE"
    archive = ROOT / f"docs/results/2026-11-29-MI300X-{tag}-gang-profiling"
    comparisons = {}
    for engine in ("transformers", "fleet"):
        ref = load(lzma.decompress((archive / f"{engine}-logits.safetensors.xz").read_bytes()))
        prefix = "free" if engine == "transformers" and model == "deepseek" else "prompt"
        out = []
        for j in (0, 1):
            slot = plain["slot_order"].index(j)
            x, y = tensors[plain["row_keys"]["free"][slot]], ref[f"{prefix}{j}"]
            n = min(len(x), len(y))
            a, b = x[:n].argmax(-1), y[:n].argmax(-1)
            mismatch = (a != b).nonzero().flatten()
            first = int(mismatch[0]) + 1 if len(mismatch) else None
            end = first or n
            xf, yf = x[:end].float(), y[:end].float()
            err = xf - yf
            out.append(dict(prompt=j, common_input_steps=end, first_different_token=first,
                            fleet_id=int(a[end-1]) if first else None,
                            reference_id=int(b[end-1]) if first else None,
                            max_l2=(err.norm(dim=-1) / yf.norm(dim=-1)).max().item(),
                            max_peak=(err.abs().amax(dim=-1) / yf.abs().amax(dim=-1)).max().item()))
        comparisons[engine] = out
    return comparisons

def plot_decode(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.5, 4.4))
    labels = ["Ordinary", "Compiled, off", "W13", "W2", "W13 + W2"]
    for ax, model, title in zip(axes, ("mixtral", "deepseek"),
                                ("Mixtral-8x7B", "DeepSeekMoE-16B"), strict=True):
        for batch, offset, color in [(8, -0.18, "#326b8f"), (32, 0.18, "#ce7839")]:
            rows = summary[f"{model}-b{batch}"]
            baseline = rows["plain"]["metrics"]["decode_ms_per_step"]
            ratios = [rows[p]["metrics"]["decode_ms_per_step"] / baseline for p in POLICIES]
            hi, lo = [], []
            for p, r in zip(POLICIES, ratios, strict=True):
                low, high = rows[p]["decode_range_ms"]
                lo.append(r - low / baseline)
                hi.append(high / baseline - r)
            ax.barh([i + offset for i in range(5)], ratios, height=0.32,
                    xerr=[lo, hi], error_kw={"linewidth": 0.8, "capsize": 2},
                    label=f"Batch {batch}", color=color)
        ax.axvline(1, color="#474747", linewidth=0.9, linestyle="--")
        ax.set(yticks=range(5), yticklabels=labels, title=title, xlabel="Decode step latency / ordinary")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.suptitle("Fleet on MI300X: batched greedy decoding, lower is faster")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model in ("deepseek", "mixtral"):
        for batch in (8, 32):
            tag = f"{model}-b{batch}"
            raw, tensors, rows = {}, {}, {}
            plain = json.loads((args.root / f"{tag}-plain/result.json").read_text())
            for policy in POLICIES:
                folder = args.root / f"{tag}-{policy}"
                raw[policy] = json.loads((folder / "result.json").read_text())
                rows[policy] = verify_and_summarize(folder, model, batch, policy, plain, tensors)
            if rows["plain"]["graph_sha256"] != rows["compiled"]["graph_sha256"]:
                raise ValueError(f"{tag}: compile-only control changed the graph")
            write(args.out / f"{tag}-free-prefix.json", free_prefixes(plain, tensors, model))
            write(args.out / f"{tag}-runs.json", raw)
            (args.out / f"{tag}-scores.safetensors.xz").write_bytes(
                lzma.compress(save(tensors), preset=3))
            summary[tag] = rows
    write(args.out / "summary.json", summary)
    plot_decode(summary, args.out / "decode-relative.png")


if __name__ == "__main__":
    main()
