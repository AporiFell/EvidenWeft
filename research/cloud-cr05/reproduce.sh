#!/usr/bin/env bash
set -euo pipefail
research=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$research/../.." && pwd)
workspace=$(realpath -m "${1:?Pass a scratch directory outside the repository}")
visureach=$(realpath "${2:?Pass the VisuReach checkout}")
python=${CR05_PYTHON:-python3}
jobs=${CR05_JOBS:-3}
case "$workspace/" in
  "$repo/"*|"$visureach/"*) echo 'Use a separate output directory' >&2; exit 2 ;;
esac
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" -B "$research/lock.py"
prior="$workspace/cr04"
new="$workspace/cr05"
toolkit=4b600cc0aa31244098024da4d2c570424f2acfec
release=2f17ed1264834245d5c634ecf30baaf47f4996d4
for rev in "$toolkit" "$release"; do
  if ! git -C "$visureach" cat-file -e "$rev^{commit}"; then
    git -C "$visureach" fetch origin "$rev"
  fi
done
mkdir -p "$prior/plugin" "$new"
if [[ ! -d "$prior/runtime/plugin" || ! -d "$prior/history/benchmark" ]]; then
  bash "$repo/research/cloud-cr01/prepare.sh" "$prior" "$visureach"
fi
git -C "$visureach" archive "$toolkit" | tar -x -C "$prior/plugin"
git -C "$repo" show de3cd979dfcebb043c5955a9e125a6c4b702c25c:dacf_round3/sampling.py > "$prior/dacf-sampling.py"
for path in runtime history plugin; do
  if [[ ! -e "$new/$path" ]]; then ln -s "$prior/$path" "$new/$path"; fi
done
"$python" -B "$research/replay.py" "$workspace/historical.json.gz"
cr04="$repo/research/cloud-cr04"
for split in development holdout; do
  "$python" -B "$cr04/fixtures.py" "$prior" "$split"
  for phase in dense bundle density; do
    "$python" -B "$cr04/pipeline.py" "$prior" "$split" "$phase" --jobs "$jobs"
  done
  "$python" -B "$cr04/gap_plan.py" "$prior" "$split"
  "$python" -B "$research/run_cases.py" "$prior" "$split" "$workspace/exposed-queries" --jobs "$jobs"
  "$python" -B "$research/evaluate.py" "$prior" "$workspace/exposed-queries" "$split" "$workspace/results" --exposed
done
"$python" -B "$research/fixtures_new.py" "$new"
for phase in dense bundle; do
  "$python" -B "$cr04/pipeline.py" "$new" holdout "$phase" --jobs "$jobs"
done
"$python" -B "$research/run_cases.py" "$new" holdout "$workspace/holdout-queries" --jobs "$jobs"
"$python" -B "$research/evaluate.py" "$new" "$workspace/holdout-queries" holdout "$workspace/results"
"$python" -B "$research/export_results.py" "$prior" "$workspace/exposed-queries" "$new" "$workspace/holdout-queries" "$workspace/historical.json.gz" "$workspace/results"
"$python" -B "$research/plot_curves.py" "$workspace/results"
"$python" -B "$research/check_results.py" "$workspace/results"
