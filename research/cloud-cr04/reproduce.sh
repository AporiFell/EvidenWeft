#!/usr/bin/env bash
set -euo pipefail
research=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$research/../.." && pwd)
out=$(realpath -m "${1:?Pass a writable scratch directory outside both repos}")
visureach=$(realpath "${2:?Pass the VisuReach checkout}")
python=${CR04_PYTHON:-python3}
jobs=${CR04_JOBS:-3}
case "$out/" in
  "$repo/"*|"$visureach/"*) echo 'Use a separate output directory' >&2; exit 2 ;;
esac
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" -B "$research/toolchain-lock.py"

release=2f17ed1264834245d5c634ecf30baaf47f4996d4
plugin=4b600cc0aa31244098024da4d2c570424f2acfec
for rev in "$release" "$plugin"; do
  if ! git -C "$visureach" cat-file -e "$rev^{commit}"; then
    git -C "$visureach" fetch origin "$rev"
  fi
done
if [[ ! -d "$out/runtime/plugin" || ! -d "$out/history/benchmark" ]]; then
  bash "$repo/research/cloud-cr01/prepare.sh" "$out" "$visureach"
fi
mkdir -p "$out/plugin"
git -C "$visureach" archive "$plugin" | tar -x -C "$out/plugin"
git -C "$repo" show de3cd979dfcebb043c5955a9e125a6c4b702c25c:dacf_round3/sampling.py > "$out/dacf-sampling.py"
for split in development holdout; do
  "$python" -B "$research/fixtures.py" "$out" "$split"
  for run in dense bundle density; do
    "$python" -B "$research/pipeline.py" "$out" "$split" "$run" --jobs "$jobs"
  done
  node "$research/navigation.mjs" "$out" "$split" "$(command -v "$python")"
  "$python" -B "$research/gap_plan.py" "$out" "$split"
  node "$research/gap.mjs" "$out" "$split" "$(command -v "$python")"
  "$python" -B "$research/score.py" "$out" "$split" "$out/scored"
done
"$python" -B "$research/regression.py" "$out"
node "$out/plugin/research/capability_directory/check.mjs" "$out/capability-check" "$(command -v "$python")"
node "$out/plugin/research/capability_directory/measure_burden.mjs" "$out/disclosure-burden"
node "$research/raster_replay.mjs" "$out" "$(command -v "$python")"
node "$research/raster_replay.mjs" "$out" "$(command -v "$python")" holdout
stage18_replay=$(mktemp -d "$out/stage18-replay.XXXXXX")
node "$out/plugin/research/stage18/check.mjs" "$out/raster-replay/cr04-d-micro/bundle" "$stage18_replay/check" "$(command -v "$python")" "$out/runtime/plugin"
mkdir -p "$out/stage18-regression"
cp "$stage18_replay/check/result.json" "$out/stage18-regression/result.json"
node "$research/route_replay.mjs" "$out" "$(command -v "$python")"
"$python" -B "$research/export.py" "$out" "$out/scored" "$out/export"
"$python" -B "$research/check_export.py" "$out/export"
