#!/usr/bin/env bash
# Run in the MI300X Fleet environment. A fresh directory retains each JIT's own task graph.
set -euo pipefail
checkpoint=$(realpath "${1:?local DeepSeekMoE-16B-base checkpoint directory required}")
run=$(realpath -m "${2:?result directory required}")
mkdir -p "$run"
# Validate the single required shard and the code used as the independent oracle once.
(cd "$checkpoint" && sha256sum -c - <<'HASHES'
90b014e0c17f625e69057e97a7e7854e157f5213ba6e422f1bbbb4acf73b6ef1  model-00001-of-00007.safetensors
96acbeee8968ee87c96a6faf36b1a9f754aaa6f7a1c000d0d2f7b8078f1913b3  config.json
c39b0ce3c52b1e786cbde2aea93bf35994379f617f1d50a9851f40db134aa78c  configuration_deepseek.py
c21ae68b8466d020cdfaa3a27acbd51acfe6664d8fc1d112902540b964816158  modeling_deepseek.py
a08b02921f08548065a7b2ec13b2ffeed873231add60f9c3c7b08b04f2cc212a  tokenizer.json
8002987f8873311a4618c8928cc16c733066e7c9cb85c72b7ef7d9805ca03e24  model.safetensors.index.json
HASHES
)
export HF_HUB_OFFLINE=1 USE_CK_FMHA=0
for batch in 1 8 32; do
  for mode in dense ordinary gang; do
    layer=1
    flags=()
    if [[ $mode == dense ]]; then layer=0; fi
    if [[ $mode == gang ]]; then flags+=(--gang-w2); fi
    dir="$run/l$layer-b$batch-$mode"
    mkdir -p "$dir"
    (cd "$dir" && python "$MIRAGE_HOME/experiments/check_mi300x_deepseek.py" \
      --checkpoint "$checkpoint" --batch "$batch" --layer "$layer" --save-outputs outputs.safetensors "${flags[@]}" > log 2>&1)
  done
done
python "$MIRAGE_HOME/experiments/summarize_mi300x_deepseek.py" "$run"
