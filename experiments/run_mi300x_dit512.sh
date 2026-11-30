#!/usr/bin/env bash
# Use an empty output directory. Each reference and policy gets its own JIT build.
set -euo pipefail
ck=$(realpath "${1:?expected the official DiT-XL-2-512x512.pt}")
official=$(realpath "${2:?expected facebookresearch/DiT checkout}")
out=$(realpath -m "${3:?expected a new output directory}")
repo=$(cd "$(dirname "$0")/.." && pwd)
export MIRAGE_HOME="$repo" MIRAGE_ROOT="$repo" AMDGPU_TARGETS=gfx942
mkdir "$out"
for batch in 1 4; do
  mkdir "$out/ref-b$batch"
  (cd "$out/ref-b$batch" && python "$repo/experiments/check_mi300x_dit.py" \
    --official "$official" --checkpoint "$ck" --batch "$batch" \
    --image-size 512 --dtype bfloat16 >log 2>&1)
done
run() {
  local batch=$1 policy=$2 dir="$out/b$1-$2"
  mkdir "$dir"
  (cd "$dir" && python "$repo/experiments/benchmark_mi300x_dit_gang.py" \
    --checkpoint "$ck" --baseline "$out/ref-b$batch" --policy "$policy" \
    --alternate last-patch >log 2>&1)
}
# Same uninstrumented run order as the 256 benchmark.
run 1 both
run 1 plain
run 4 both
run 4 compiled
run 1 compiled
run 4 plain
run 1 qkv
run 4 mlp
run 1 mlp
run 4 qkv
python "$repo/experiments/summarize_mi300x_dit_gang.py" "$out" --forward-only
