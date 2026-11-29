#!/usr/bin/env bash
# Run inside the configured Fleet ROCm container: bash .../run_mi300x_dit_gang.sh CHECKPOINT NEW_DIRECTORY
set -euo pipefail
ck=$(realpath "${1:?expected a DiT-XL/2-256 checkpoint}")
out=$(realpath -m "${2:?expected a new output directory}")
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$out"
export MIRAGE_HOME="$repo" MIRAGE_ROOT="$repo"
python "$repo/experiments/mixtral_performance/prepare_trace.py" "$repo" "$out/trace-jit"
run() {
  local batch=$1 policy=$2 tree="$repo" dir="$out/b$1-$2"
  local flags=()
  if [[ ${3:-} == trace ]]; then
    dir="$out/trace-$policy"
    tree="$out/trace-jit"
    flags+=(--trace)
  elif [[ ${3:-} == dispatch ]]; then
    dir="$out/dispatch-$policy"
    tree="$out/dispatch-jit"
    flags+=(--dispatch)
  fi
  mkdir "$dir"
  (cd "$dir" && MIRAGE_ROOT="$tree" python "$repo/experiments/benchmark_mi300x_dit_gang.py" \
    --checkpoint "$ck" --baseline "$repo/docs/results/2026-11-29-MI300X-DiT-BF16/b$batch-bf16" \
    --policy "$policy" "${flags[@]}" >log 2>&1)
}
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
for policy in plain compiled both qkv mlp; do run 1 "$policy" trace; done
python "$repo/experiments/mixtral_performance/prepare_trace.py" "$repo" "$out/dispatch-jit" --scheduler-only --dispatch
for policy in compiled both plain; do run 1 "$policy" dispatch; done
python "$repo/experiments/summarize_mi300x_dit_gang.py" "$out"
python "$repo/experiments/plot_mi300x_dit_gang.py" "$out"
