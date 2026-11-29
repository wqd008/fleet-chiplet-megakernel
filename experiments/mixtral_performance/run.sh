#!/usr/bin/env bash
# Run inside the Fleet MI300X container after sourcing its ROCm environment.
set -euo pipefail
ckpt=$(realpath "${1:?checkpoint directory required}")
run=$(realpath -m "${2:?new output directory required}")
src="$MIRAGE_HOME/experiments/mixtral_performance"
mkdir -p "$run"
export HF_HUB_OFFLINE=1 USE_CK_FMHA=0
export MIRAGE_ROOT="$MIRAGE_HOME"
for policy in w13 plain both compiled w2; do
  mkdir -p "$run/main/$policy"
  (cd "$run/main/$policy" && python "$src/benchmark.py" "$ckpt" "$policy" >run.log 2>&1)
done
python "$src/prepare_trace.py" "$MIRAGE_HOME" "$run/trace-jit"
export MIRAGE_ROOT="$run/trace-jit"
for policy in compiled w13 w2 both plain; do
  mkdir -p "$run/trace/$policy"
  (cd "$run/trace/$policy" && python "$src/benchmark.py" "$ckpt" "$policy" --timeline >run.log 2>&1)
done
mkdir -p "$run/reference"
(cd "$run/reference" && python "$MIRAGE_HOME/demo/mixtral/generate.py" --checkpoint "$ckpt" \
  --backend transformers --max-new-tokens 32 --output . >run.log 2>&1)
for policy in compiled both; do
  mkdir -p "$run/row1/$policy"
  (cd "$run/row1/$policy" && python "$src/benchmark.py" "$ckpt" "$policy" --steps 8 \
    --timeline --single-row-trace >run.log 2>&1)
done
python "$src/prepare_trace.py" "$MIRAGE_HOME" "$run/barrier-jit" --scheduler-only
export MIRAGE_ROOT="$run/barrier-jit"
for policy in compiled w13 w2 both plain; do
  mkdir -p "$run/watch/$policy"
  (cd "$run/watch/$policy" && python "$src/benchmark.py" "$ckpt" "$policy" --barriers >run.log 2>&1)
done
python "$src/prepare_trace.py" "$MIRAGE_HOME" "$run/dispatch-jit" --scheduler-only --dispatch
export MIRAGE_ROOT="$run/dispatch-jit"
for policy in compiled w13; do
  mkdir -p "$run/dispatch/$policy"
  (cd "$run/dispatch/$policy" && python "$src/benchmark.py" "$ckpt" "$policy" --barriers >run.log 2>&1)
done
mkdir -p "$run/evidence"
python "$src/check_barriers.py" "$run" "$run/evidence/barriers.json" --include-dispatch
python "$src/analyze.py" "$run" "$run/evidence"
python "$src/plot_timeline.py" "$run/evidence"
