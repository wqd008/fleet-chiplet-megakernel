#!/usr/bin/env bash
# Full-model correctness check. Run inside the ROCm environment.
set -eu
export MIRAGE_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MIRAGE_ROOT="$MIRAGE_HOME" AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx942}"
export USE_GANG="${USE_GANG:-1}" USE_GANG_MOE="${USE_GANG_MOE:-1}" USE_CK_FMHA="${USE_CK_FMHA:-0}"
run_dir="${RUN_DIR:-$(mktemp -d)}"
mkdir -p "$run_dir"
cd "$run_dir"
echo "Fleet run directory: $PWD"
exec "${PYTHON:-python3}" "$MIRAGE_HOME/demo/qwen3/demo_30B_A3B.py" --use-mirage --verify-greedy \
  --model "${MODEL:-Qwen/Qwen3-30B-A3B}" --max-num-batched-tokens "${BS:-1}" \
  --max-num-batched-requests "${BS:-1}" --page-size "${PAGE_SIZE:-128}" \
  --max-seq-length "${MAXSEQ:-512}" --max-new-tokens "${MAXNEW:-12}" --ignore-eos \
  --prompt "${PROMPT:-What is the capital of France?}"
