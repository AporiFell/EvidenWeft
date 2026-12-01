#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cr01=$(cd "$here/../cloud-cr01" && pwd)
out=${1:?Pass an absolute output directory outside the checkout}
plugin=${2:?Pass the VisuReach checkout}
plan=${3:-one}
python=${CR02_PYTHON:-python3.12}
case "$plan" in
  one|smoke|development|holdout|all) ;;
  *) echo "Unknown plan: $plan" >&2; exit 2 ;;
esac
[[ "$out" = /* ]] || { echo 'Output must be absolute' >&2; exit 2; }
mkdir -p "$out"
exec 9>"$out/.reproduce.lock"
flock -n 9 || { echo 'A reproduction run already owns this output root' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash "$cr01/prepare.sh" "$out/data" "$plugin"
"$python" -B "$here/freeze.py" verify
"$python" -B "$here/test_cr02.py"
review_suite() {
  local suite=$1 profile=$2
  "$python" -B "$here/runner.py" "$out" --suite "$suite" --profile "$profile"
  "$python" -B "$here/review.py" "$out" --suite "$suite" --profile "$profile"
  "$python" -B "$here/evidence.py" "$out" --suite "$suite" --profile "$profile"
}
old_fixtures() {
  local args=()
  if [[ -n "${CR02_CR01_CACHE:-}" ]]; then args=(--reuse-cr01 "$CR02_CR01_CACHE"); fi
  "$python" -B "$here/fixtures.py" "$out/data" inherited "${args[@]}"
}
new_suite() {
  local suite=$1
  "$python" -B "$here/fixtures.py" "$out/data" "$suite"
  "$python" -B "$cr01/run.py" "$out/data" --suite "$suite" --modes A C M R
  review_suite "$suite" scale
}
if [[ "$plan" = one ]]; then
  "$python" -B "$here/fixtures.py" "$out/data" new-development
  printf '%s\n' '["cr02-local-pan-0"]' > "$out/data/one.json"
  "$python" -B "$cr01/run.py" "$out/data" --suite one --modes A C M R --jobs 1
  review_suite one scale
elif [[ "$plan" = smoke ]]; then
  old_fixtures
  "$python" -B "$cr01/run.py" "$out/data" --suite inherited-smoke --modes A C M R
  review_suite inherited-smoke scale
elif [[ "$plan" = development ]]; then
  new_suite new-development
  "$python" -B "$here/amr_prepare.py" "$out" "$plugin"
elif [[ "$plan" = holdout ]]; then
  new_suite new-holdout
else
  old_fixtures
  "$python" -B - "$out/data" <<'PY'
import json, sys
from pathlib import Path
path=Path(sys.argv[1])
names=set().union(*(json.loads(f.read_text()) for f in path.glob('inherited-*.json')))
(path/'inherited-review.json').write_text(json.dumps(sorted(names))+'\n')
PY
  "$python" -B "$cr01/run.py" "$out/data" --suite inherited-review --modes A C M R
  "$python" -B "$here/runner.py" "$out" --suite inherited-review --profile near
  for suite in inherited-review inherited-frozen inherited-independent; do
    "$python" -B "$here/review.py" "$out" --suite "$suite" --profile near
    "$python" -B "$here/evidence.py" "$out" --suite "$suite" --profile near
  done
  review_suite inherited-smoke scale
  new_suite new-development
  "$python" -B "$here/amr_prepare.py" "$out" "$plugin"
  new_suite new-holdout
  "$python" -B "$here/regression.py" "$out" prepare-tails
  "$python" -B "$here/runner.py" "$out" --suite paired-tails --profile near
  "$python" -B "$here/regression.py" "$out" baseline
  "$python" -B "$here/regression.py" "$out" independent
  "$python" -B "$here/regression.py" "$out" metamorphic
  "$python" -B "$here/export_results.py" "$out" "$out/export"
  "$python" -B "$here/witnesses.py" "$out" "$out/export/witnesses"
fi
