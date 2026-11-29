#!/usr/bin/env bash
# Reuse the ordinary graph to separate worker vs scheduler gang support.
set -euo pipefail
ckpt=$(realpath "${1:?checkpoint}")
run=$(realpath "${2:?run directory}")
src="$MIRAGE_HOME/experiments/deepseek_performance"
export HF_HUB_OFFLINE=1 USE_CK_FMHA=0
for keep in scheduler worker; do
  export MIRAGE_ROOT="$run/control-jit-$keep"
  python "$src/compile_control.py" prepare "$MIRAGE_HOME" "$MIRAGE_ROOT" "$keep"
  mkdir -p "$run/control/$keep"
  (cd "$run/control/$keep" && python "$src/../mixtral_performance/benchmark.py" "$ckpt" compiled --model deepseek >run.log 2>&1)
done
python "$src/compile_control.py" compare "$run"
(cd "$run/evidence" && sha256sum *.json *.json.gz *.xz *.png *.tar.gz >SHA256SUMS)
