"""Time the same per-request histories when gang changes a batch's free-running output."""
import argparse
import json
import lzma
import os
import statistics
from pathlib import Path
import subprocess
import sys

from safetensors.torch import load_file, save

from benchmark import POLICIES, digest


def archive_replays(root, tag, ordinary, out):
    data, collection, summary = {}, {}, {}
    for policy in POLICIES:
        folder = root / "common-prefix" / f"{tag}-{policy}"
        row = json.loads((folder / "result.json").read_text())
        original = json.loads((root / f"{tag}-{policy}/result.json").read_text())
        if (row["forced"] != ordinary["generated"] or row["graph_sha256"] != original["graph_sha256"]
                or len(row["samples"]) != 7 or row["prefill_launches"] != original["prefill_launches"]):
            raise ValueError(f"{folder}: mismatched replay")
        scores = load_file(folder / "scores.safetensors")
        if set(scores) != set(row["row_keys"]):
            raise ValueError("missing replay scores")
        for h, values in scores.items():
            if digest(values) != h:
                raise ValueError("invalid replay score digest")
            collection.setdefault(h, values)
        data[policy] = row
        if policy == "plain" and (row["generated"] != row["forced"] or
                                  row["row_keys"] != ordinary["row_keys"]["free"]):
            raise ValueError("replaying ordinary greedy IDs changed ordinary logits")
        l2, peak, top1 = 0.0, 0.0, 0
        for a, b in zip(row["row_keys"], data["plain"]["row_keys"], strict=True):
            x, y = collection[a].float(), collection[b].float()
            delta = x - y
            top1 += int((x.argmax(-1) != y.argmax(-1)).sum())
            l2 = max(l2, (delta.norm(dim=-1) / y.norm(dim=-1)).max().item())
            peak = max(peak, (delta.abs().amax(dim=-1) / y.abs().amax(dim=-1)).max().item())
        summary[policy] = dict(metrics={k: statistics.median(v[k] for v in row["samples"])
                                       for k in ("prefill_ms", "decode_ms_per_step", "new_tokens_per_s")},
                               max_l2_vs_plain=l2, max_peak_vs_plain=peak, different_top1=top1,
                               bitwise_vs_plain=row["row_keys"] == data["plain"]["row_keys"])
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{tag}-common-prefix.json").write_text(json.dumps(dict(summary=summary, runs=data),
                                                              indent=2, allow_nan=False) + "\n")
    (out / f"{tag}-common-prefix.safetensors.xz").write_bytes(lzma.compress(save(collection), preset=3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixtral", type=Path)
    parser.add_argument("deepseek", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="archive matched timing and logits")
    args = parser.parse_args()
    root = args.root.resolve()
    script = Path(__file__).with_name("benchmark_batch.py").resolve()
    env = dict(os.environ, HF_HUB_OFFLINE="1", USE_CK_FMHA="0", MIRAGE_ROOT=os.environ["MIRAGE_HOME"])
    for model in ("deepseek", "mixtral"):
        checkpoint = getattr(args, model).resolve()
        for batch in (8, 32):
            tag = f"{model}-b{batch}"
            ordinary = root / f"{tag}-plain/result.json"
            histories = json.loads(ordinary.read_text())["generated"]
            if all(json.loads((root / f"{tag}-{p}/result.json").read_text())["generated"] == histories
                   for p in POLICIES):
                continue
            for policy in ("plain", "w13", "both", "compiled", "w2"):
                out = root / "common-prefix" / f"{tag}-{policy}"
                out.mkdir(parents=True, exist_ok=True)
                if (out / "result.json").exists() and (out / "scores.safetensors").exists():
                    continue
                print("Common-prefix replay", tag, policy, flush=True)
                with (out / "run.log").open("w") as log:
                    subprocess.run([sys.executable, str(script), str(checkpoint), model, str(batch),
                                    policy, "--timing-prefix", str(ordinary)], cwd=out, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            archive_replays(root, tag, json.loads(ordinary.read_text()), args.out)


if __name__ == "__main__":
    main()
