#!/usr/bin/env bash
# Run in the configured MI300X Fleet container.
set -euo pipefail
ck=$(realpath "${1:?512 checkpoint required}")
official=$(realpath "${2:?official DiT checkout required}")
out=$(realpath -m "${3:?new output directory required}")
repo=$(cd "$(dirname "$0")/.." && pwd)
export MIRAGE_HOME="$repo" MIRAGE_ROOT="$repo" AMDGPU_TARGETS=gfx942
mkdir "$out"
run() {
  local batch=$1 backend=$2
  local dir="$out/b$batch-$backend"
  local flags=()
  if [[ $backend != official ]]; then
    flags+=(--reference "$out/b$batch-official/trajectory.safetensors")
  fi
  mkdir "$dir"
  echo "Running B$batch $backend"
  (cd "$dir" && python "$repo/experiments/benchmark_mi300x_dit_sampling.py" \
    "$official" "$ck" "$batch" "$backend" "${flags[@]}" >run.log 2>&1)
}
run 1 official
run 4 official
run 1 plain
run 4 both
run 4 plain
run 1 both
python "$repo/experiments/summarize_mi300x_dit_sampling.py" "$out"
