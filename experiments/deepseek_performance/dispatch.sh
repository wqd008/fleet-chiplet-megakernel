#!/usr/bin/env bash
# Run after the full benchmark in run.sh, with the same paths and ROCm environment.
set -euo pipefail
ckpt=$(realpath "${1:?checkpoint}")
run=$(realpath "${2:?benchmark directory}")
src="$MIRAGE_HOME/experiments/mixtral_performance"
export HF_HUB_OFFLINE=1 USE_CK_FMHA=0
python "$src/prepare_trace.py" "$MIRAGE_HOME" "$run/dispatch-jit" --scheduler-only --dispatch
export MIRAGE_ROOT="$run/dispatch-jit"
for policy in plain compiled w13 w2 both; do
  mkdir -p "$run/dispatch/$policy"
  (cd "$run/dispatch/$policy" && python "$src/benchmark.py" "$ckpt" "$policy" --model deepseek --barriers >run.log 2>&1)
done
python "$src/check_barriers.py" "$run" "$run/evidence/dispatch.json" --dispatch-only plain compiled w13 w2 both
