"""Compare fresh Mixtral GPU runs on shared prefixes and verify both Fleet policies."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import torch
from safetensors.torch import load, load_file


# BF16 full-decoder checks. The greedy decision is checked separately at every step.
RELATIVE_L2_LIMIT = 0.03
PEAK_FRACTION_LIMIT = 0.06


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def leaders(scores):
    vals, ids = scores.topk(2)
    return dict(ids=ids.tolist(), logits=vals.tolist(), margin=(vals[0] - vals[1]).item())


def compare(root, archived=False):
    records, logits = {}, {}
    if archived:
        evidence = json.loads((root / "results.json").read_text())
        records = evidence["runs"]
        for name in ("fleet", "transformers"):
            logits[name] = load(lzma.decompress((root / f"{name}.safetensors.xz").read_bytes()))
        for mode in ("ordinary", "gang"):
            logits[mode] = logits["fleet"]
        for i, expected in enumerate(evidence["between_w2"]):
            for mode in records:
                if sha(logits[mode][f"prompt{i}"]) != expected[f"{mode}_sha256"]:
                    raise ValueError(f"archive digest mismatch for {mode}, prompt {i}")
    else:
        for mode in ("transformers", "ordinary", "gang"):
            records[mode] = json.loads((root / mode / "generation.json").read_text())
            logits[mode] = load_file(str(root / mode / "logits.safetensors"))
    ref = records["transformers"]
    if len(ref["prompts"]) < 2 or len({tuple(p["prompt_ids"]) for p in ref["prompts"]}) < 2:
        raise ValueError("need at least two distinct prompts")
    report = dict(checkpoint=ref["checkpoint"], layers=ref["num_layers"], vocabulary=ref["vocabulary"],
                  limits=dict(relative_l2=RELATIVE_L2_LIMIT, peak_fraction=PEAK_FRACTION_LIMIT),
                  runs=records, comparisons=[])
    passed = True
    for mode in ("ordinary", "gang"):
        run = records[mode]
        for key in ("checkpoint", "num_layers", "vocabulary", "max_new_tokens"):
            if run[key] != ref[key]:
                raise ValueError(f"{mode}: different {key}")
        if ref["num_layers"] != 32 or ref["vocabulary"] != 32000 or len(run["prompts"]) != len(ref["prompts"]):
            raise ValueError("expected the complete 32-layer, 32000-token Mixtral decoder")
        for i, expected in enumerate(ref["prompts"]):
            actual = run["prompts"][i]
            if actual["prompt_ids"] != expected["prompt_ids"]:
                raise ValueError(f"{mode}: different prompt tokenization")
            a, b = logits[mode][f"prompt{i}"], logits["transformers"][f"prompt{i}"]
            ids, ref_ids = actual["generated_ids"], expected["generated_ids"]
            if a.shape != (len(ids), ref["vocabulary"]) or b.shape != (len(ref_ids), ref["vocabulary"]):
                raise ValueError("unexpected trace length or vocabulary width")
            if a.argmax(-1).tolist() != ids or b.argmax(-1).tolist() != ref_ids:
                raise ValueError("trace argmax differs from the emitted token")
            rows = []
            for step in range(min(len(ids), len(ref_ids))):
                # After the first different token, subsequent free-running scores have different inputs.
                x, y = a[step].float(), b[step].float()
                delta = x - y
                rel = (delta.norm() / y.norm()).item()
                peak = (delta.abs().max() / y.abs().max()).item()
                ok = bool(torch.isfinite(delta).all()) and rel <= RELATIVE_L2_LIMIT and peak <= PEAK_FRACTION_LIMIT
                rows.append(dict(step=step + 1, relative_l2=rel, peak_fraction=peak,
                                 max_abs=delta.abs().max().item(), rmse=delta.square().mean().sqrt().item(),
                                 fleet=leaders(x), transformers=leaders(y), logits_pass=ok))
                if ids[step] != ref_ids[step]:
                    break
            ok = (len(ids) >= 2 and ids == ref_ids and all(r["logits_pass"] for r in rows))
            report["comparisons"].append(dict(backend=mode, prompt=i, steps=rows, pass_all=ok))
            passed &= ok
    report["between_w2"] = []
    for i in range(len(ref["prompts"])):
        a, b = (logits[m][f"prompt{i}"] for m in ("ordinary", "gang"))
        same = a.shape == b.shape and torch.equal(a, b)
        report["between_w2"].append(dict(prompt=i, bitwise_equal=same, ordinary_sha256=sha(a),
                                          gang_sha256=sha(b), transformers_sha256=sha(logits["transformers"][f"prompt{i}"])))
    report["pass_all"] = passed
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing transformers, ordinary and gang runs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--archived", action="store_true", help="verify the published compressed traces")
    args = parser.parse_args()
    report = compare(args.root, archived=args.archived)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for item in report["comparisons"]:
        print(item["backend"], item["prompt"], "PASS" if item["pass_all"] else "FAIL",
              "compared_steps", len(item["steps"]), "max_relative_l2", max(x["relative_l2"] for x in item["steps"]))
    raise SystemExit(0 if report["pass_all"] else 1)
