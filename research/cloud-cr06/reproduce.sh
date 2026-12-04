#!/usr/bin/env bash
set -euo pipefail
research=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$research/../.." && pwd)
scratch=$(realpath -m "${1:?Pass a scratch root outside all checkouts}")
visureach=$(realpath "${2:?Pass the VisuReach checkout}")
prediloom=$(realpath "${3:?Pass the PrediLoom checkout}")
python=${CR06_PYTHON:-python3}
jobs=${CR06_JOBS:-3}
case "$scratch/" in
  "$repo/"*|"$visureach/"*|"$prediloom/"*) echo 'Use a separate scratch directory' >&2; exit 2 ;;
esac
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" -B "$research/lock.py"
"$python" -B "$research/test_protocol.py"
release=2f17ed1264834245d5c634ecf30baaf47f4996d4
plugin=4b600cc0aa31244098024da4d2c570424f2acfec
api=09860d6ee29a8f5f6dc4f756525ac0362fdf1829
for rev in "$release" "$plugin"; do
  git -C "$visureach" cat-file -e "$rev^{commit}" || git -C "$visureach" fetch origin "$rev"
done
git -C "$prediloom" cat-file -e "$api^{commit}" || git -C "$prediloom" fetch origin "$api"
base="$scratch/cr04"
work="$scratch/cr06"
mkdir -p "$base/plugin" "$work/prediloom"
if [[ ! -d "$base/runtime/plugin" || ! -d "$base/history/benchmark" ]]; then
  bash "$repo/research/cloud-cr01/prepare.sh" "$base" "$visureach"
fi
git -C "$visureach" archive "$plugin" | tar -xf - -C "$base/plugin"
git -C "$prediloom" archive "$api" | tar -xf - -C "$work/prediloom"
(cd "$work/prediloom" && "$python" -B -m unittest discover -s tests)
cr01="$repo/research/cloud-cr01"
cr04="$repo/research/cloud-cr04"
cr05="$repo/research/cloud-cr05"
for family in cr01 cr02 cr03; do
  target="$scratch/$family"
  if [[ "$family" != cr01 ]]; then target="$target/data"; fi
  "$python" -B "$research/prepare_early.py" "$family" "$target"
  for subdir in runtime history; do
    if [[ ! -e "$target/$subdir" ]]; then ln -s "$base/$subdir" "$target/$subdir"; fi
  done
  "$python" -B "$cr01/run.py" "$target" --suite cr06-basis --modes C --jobs "$jobs"
done
for split in development holdout; do
  "$python" -B "$cr04/fixtures.py" "$base" "$split"
  "$python" -B "$cr04/pipeline.py" "$base" "$split" dense --jobs "$jobs"
done
older="$scratch/cr05/new"
"$python" -B "$cr05/fixtures_new.py" "$older"
for subdir in runtime history; do
  if [[ ! -e "$older/$subdir" ]]; then ln -s "$base/$subdir" "$older/$subdir"; fi
done
"$python" -B "$cr04/pipeline.py" "$older" holdout dense --jobs "$jobs"
"$python" -B - "$base" "$cr04" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2])
from pipeline import bundle

for name in ('cr04-d-micro','cr04-d-parallax'):
    bundle(Path(sys.argv[1]),name)
PY
"$python" -B "$research/fixtures_new.py" "$work/new"
for split in exposed holdout; do
  "$python" -B "$research/reference.py" "$scratch" "$work" "$split" --jobs "$jobs"
done
"$python" -B "$research/analysis.py" "$scratch" "$work"
"$python" -B "$research/originals.py" "$scratch" "$work"
"$python" -B "$research/requirement.py" "$work/prediloom" "$base/plugin" "$work" "$work/forms.json"
node "$research/host_check.mjs" "$base" "$work" "$(command -v "$python")"
"$python" -B "$research/supplement.py" "$scratch" "$work"
"$python" -B "$research/export.py" "$work" "$work/results"
"$python" -B "$research/form_cli.py" "$work/prediloom" "$base/plugin" "$work/results" cr06-h-flat-interruption \
  "$research/example-requirements.json" "$work/results/example-form-result.json"
"$python" -B "$research/check_results.py" "$work/results"
