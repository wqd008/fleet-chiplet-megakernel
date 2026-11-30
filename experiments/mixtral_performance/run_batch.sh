#!/usr/bin/env bash
# Source the Fleet gfx942 environment and supply the two verified checkpoint directories.
set -euo pipefail
mixtral=$(realpath "${1:?Mixtral checkpoint directory required}")
deepseek=$(realpath "${2:?DeepSeek checkpoint directory required}")
out=$(realpath -m "${3:?output directory required}")
src=${MIRAGE_HOME:?source the Fleet environment}/experiments/mixtral_performance
export MIRAGE_ROOT="$MIRAGE_HOME" HF_HUB_OFFLINE=1 USE_CK_FMHA=0
mkdir -p "$out"
for batch in 8 32; do
  for policy in plain w13 both compiled w2; do
    for model in deepseek mixtral; do
      dir="$out/$model-b$batch-$policy"
      mkdir -p "$dir"
      if [[ -s "$dir/result.json" && -s "$dir/scores.safetensors" ]]; then continue; fi
      echo "Starting $model b$batch $policy"
      (cd "$dir" && python "$src/benchmark_batch.py" "${!model}" "$model" "$batch" "$policy" >run.log 2>&1)
    done
  done
done
