#!/usr/bin/env bash
# Source the Fleet ROCm environment first. Use a fresh output directory.
set -euo pipefail
ckpt=$(realpath "${1:?checkpoint directory}")
run=$(realpath -m "${2:?output directory}")
src="$MIRAGE_HOME/experiments/mixtral_performance"
here="$MIRAGE_HOME/experiments/deepseek_performance"
export HF_HUB_OFFLINE=1 USE_CK_FMHA=0 MIRAGE_ROOT="$MIRAGE_HOME"
measure() {
  local group=$1 policy=$2
  shift 2
  mkdir -p "$run/$group/$policy"
  (cd "$run/$group/$policy" && python "$src/benchmark.py" "$ckpt" "$policy" --model deepseek "$@" >run.log 2>&1)
}
for policy in w13 plain both compiled w2; do
  measure main "$policy"
done
python "$src/prepare_trace.py" "$MIRAGE_HOME" "$run/trace-jit" --router-experts 64
export MIRAGE_ROOT="$run/trace-jit"
for policy in compiled w13 w2 both plain; do
  measure trace "$policy" --timeline
done
for policy in compiled both; do
  measure row1 "$policy" --timeline --single-row-trace --steps 8
done
mkdir -p "$run/reference"
(cd "$run/reference" && python "$MIRAGE_HOME/demo/deepseek/generate.py" --checkpoint "$ckpt" --backend transformers --max-new-tokens 32 --output . >run.log 2>&1)
python "$here/analyze.py" "$run" "$run/evidence"
python "$here/plot.py" "$run/evidence"
