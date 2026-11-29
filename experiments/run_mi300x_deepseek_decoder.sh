#!/usr/bin/env bash
# Run inside the configured MI300X Fleet container.
set -euo pipefail
ckpt=$(realpath "${1:?local DeepSeekMoE-16B-base snapshot required}")
run=$(realpath -m "${2:?result directory required}")
repo=${MIRAGE_HOME:?source the Fleet ROCm environment first}
export HF_HUB_OFFLINE=1 USE_CK_FMHA=0
(cd "$ckpt" && sha256sum -c "$repo/docs/results/2026-11-29-MI300X-DeepSeekMoE-decoder/weights.sha256")
for mode in transformers ordinary gang; do
  dir="$run/$mode"
  mkdir -p "$dir"
  extra=()
  if [[ $mode != transformers ]]; then extra+=(--reference "$run/transformers/generation.json"); fi
  (cd "$dir"; python "$repo/demo/deepseek/generate.py" --checkpoint "$ckpt" --backend "$mode" \
    --output . "${extra[@]}" >run.log 2>&1)
done
status=0
python "$repo/experiments/check_mi300x_deepseek_generation.py" "$run" --output "$run/evidence" || status=$?
if [[ $status != 0 && -f "$run/evidence/results.json" ]]; then
  decision=$(python - "$run/evidence/results.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))["comparisons"]["ordinary"]
for r in rows:
    if not r["greedy_equal"] and r["matching_greedy_prefix"] < len(r["fixed_steps"]):
        print(r["prompt"], r["matching_greedy_prefix"] + 1)
        break
PY
)
  if [[ -n $decision ]]; then
    read -r prompt step <<< "$decision"
    mkdir -p "$run/probe"
    (cd "$run/probe"; python "$repo/experiments/check_mi300x_deepseek_decision.py" \
      --checkpoint "$ckpt" --root "$run" --prompt "$prompt" --step "$step" --output "$run/evidence/decision.json")
  fi
fi
exit "$status"
