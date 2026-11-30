#!/usr/bin/env bash
# In the configured gfx942 container, supply the 512 checkpoint and a new directory.
set -euo pipefail
ck=$(realpath "${1:?expected DiT-XL-2-512x512.pt}")
out=$(realpath -m "${2:?expected a new output directory}")
repo=$(cd "$(dirname "$0")/.." && pwd)
base="$repo/docs/results/2026-11-30-MI300X-DiT-XL-2-512/ref-b4"
export MIRAGE_HOME="$repo" AMDGPU_TARGETS=gfx942
mkdir "$out"
prepare="$repo/experiments/mixtral_performance/prepare_trace.py"
python "$prepare" "$repo" "$out/worker-jit" --interval-capacity 4096
python "$prepare" "$repo" "$out/scheduler-jit" --scheduler-only --dispatch --watch-capacity 16384
run() {
  local mode=$1 policy=$2 dir="$out/$1-$2" tree="$repo"
  local flags=()
  case "$mode" in
    trace) tree="$out/worker-jit"; flags+=(--trace --probe-trials 3) ;;
    dispatch) tree="$out/scheduler-jit"; flags+=(--dispatch --stage-events) ;;
  esac
  mkdir "$dir"
  (cd "$dir" && MIRAGE_ROOT="$tree" python "$repo/experiments/benchmark_mi300x_dit_gang.py" \
    --checkpoint "$ck" --baseline "$base" --policy "$policy" --alternate last-patch \
    "${flags[@]}" >log 2>&1)
}
run clean plain
run trace plain
run trace both
run trace compiled
run clean both
run dispatch compiled
run dispatch plain
run dispatch both
run clean compiled
python "$repo/experiments/summarize_mi300x_dit512_xcd.py" "$out"
python "$repo/experiments/plot_mi300x_dit_gang.py" "$out" --batch4-512
