#!/usr/bin/env bash
set -euo pipefail
research=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$research/../.." && pwd)
scratch=$(realpath -m "${1:?Pass a scratch root outside the checkouts}")
visureach=$(realpath "${2:?Pass the VisuReach checkout}")
prediloom=$(realpath "${3:?Pass the PrediLoom checkout}")
python=${CR07_PYTHON:-python3}
jobs=${CR07_JOBS:-3}
case "$scratch/" in
  "$repo/"*|"$visureach/"*|"$prediloom/"*) echo 'Use a separate scratch directory' >&2; exit 2 ;;
esac
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base="$scratch/cr04"
work="$scratch/cr07"
prior05="$scratch/cr05/new"
prior06="$scratch/cr06/new"
cr04="$repo/research/cloud-cr04"
mkdir -p "$base/plugin" "$work/prediloom" "$prior05" "$prior06"
"$python" -B "$research/lock.py"
"$python" -B "$research/test_protocol.py"
release=2f17ed1264834245d5c634ecf30baaf47f4996d4
capabilities=4b600cc0aa31244098024da4d2c570424f2acfec
pl=09860d6ee29a8f5f6dc4f756525ac0362fdf1829
for rev in "$release" "$capabilities"; do
  git -C "$visureach" cat-file -e "$rev^{commit}" || git -C "$visureach" fetch origin "$rev"
done
git -C "$prediloom" cat-file -e "$pl^{commit}" || git -C "$prediloom" fetch origin "$pl"
if [[ ! -d "$base/runtime/plugin" || ! -d "$base/history/benchmark" ]]; then
  bash "$repo/research/cloud-cr01/prepare.sh" "$base" "$visureach"
fi
git -C "$visureach" archive "$capabilities" | tar -xf - -C "$base/plugin"
git -C "$prediloom" archive "$pl" | tar -xf - -C "$work/prediloom"
(cd "$work/prediloom" && "$python" -B -m unittest discover -s tests)
"$python" -B "$cr04/fixtures.py" "$base" development
"$python" -B "$repo/research/cloud-cr05/fixtures_new.py" "$prior05"
"$python" -B "$repo/research/cloud-cr06/fixtures_new.py" "$prior06"
"$python" -B "$research/fixtures.py" "$scratch" "$work"
for name in runtime history plugin; do
  if [[ ! -e "$work/new/$name" ]]; then ln -s "$base/$name" "$work/new/$name"; fi
done
"$python" -B "$repo/research/cloud-cr01/run.py" "$base" --suite development --modes C --jobs "$jobs" --select \
  cr04-d-micro cr04-d-flash cr04-d-boundary cr04-d-repeated cr04-d-parallax cr04-d-screen
"$python" -B "$repo/research/cloud-cr01/run.py" "$base" --suite development --modes A D --jobs "$jobs" --select \
  cr04-d-micro cr04-d-flash cr04-d-boundary
"$python" -B "$cr04/pipeline.py" "$work/new" holdout dense --jobs "$jobs"
"$python" -B "$research/prepare.py" "$scratch" "$work" --jobs "$jobs"
"$python" -B "$research/prepare.py" "$scratch" "$work" --bundles
git -C "$repo" show de3cd979dfcebb043c5955a9e125a6c4b702c25c:dacf_round3/sampling.py > "$base/dacf-sampling.py"
"$python" -B - "$base" "$cr04" "$research/study.json" <<'PY'
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[2])
from gap_plan import DACF, digest, plan

base = Path(sys.argv[1])
source = base / 'dacf-sampling.py'
assert digest(source) == DACF
spec = importlib.util.spec_from_file_location('dacf_frozen', source)
sampling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampling)
for case in json.loads(Path(sys.argv[3]).read_text())['dacf_amr']:
    plan(base, case, sampling)
PY
for case in cr04-d-micro cr04-d-flash cr04-d-boundary; do
  node "$cr04/gap.mjs" "$base" development "$(command -v "$python")" "$case"
done
node "$research/navigation.mjs" "$work" "$(command -v "$python")" query
"$python" -B "$research/evaluate.py" plan "$scratch" "$work" "$work/export"
node "$research/navigation.mjs" "$work" "$(command -v "$python")" delivery
"$python" -B "$research/evaluate.py" score "$scratch" "$work" "$work/export"
"$python" -B "$research/disclosure.py" "$work/prediloom" "$base/plugin" "$work/export/disclosure.json"
"$python" -B "$research/check_results.py" "$work/export"
