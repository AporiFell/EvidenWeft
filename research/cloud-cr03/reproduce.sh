#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
runtime=${2:?Use an existing VisuReach checkout with the frozen tag}
out=${1:?Pass an absolute output directory}
choice=${3:-one}
python=${CR03_PYTHON:-python3.12}
cr01=$project/research/cloud-cr01
cr02=$project/research/cloud-cr02
[[ "$out" = /* ]] || { echo 'Output must be an absolute path' >&2; exit 2; }
case "$choice" in one|development|holdout|all) ;; *) exit 2;; esac
mkdir -p "$out"
exec 9>"$out/.cr03-reproduce.lock"
flock -n 9 || { echo 'Another reproduction process owns this output root' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash "$cr01/prepare.sh" "$out/data" "$runtime"
"$python" -B "$here/protocol.py" verify
"$python" -B "$here/test_cr03.py"
panel=$out/panel
case_name=cr03-join-0-episode
experiment() {
  local split=$1
  "$python" -B "$here/media.py" "$out/data" "$split"
  if [[ "$choice" = one ]]; then printf '["%s"]\n' "$case_name" > "$out/data/$split.json"; fi
  "$python" -B "$cr02/runner.py" "$out" --suite "$split" --profile scale
  "$python" -B "$cr01/run.py" "$out/data" --suite "$split" --modes A C R
  "$python" -B "$here/experiment.py" "$out" "$panel" "$split"
  "$python" -B "$here/audit.py" "$out" "$panel" "$split"
  "$python" -B "$here/nomination.py" "$out" "$panel" "$split"
}
engineering() {
  "$python" -B "$here/nomination.py" "$out" "$panel" development --query-case "$case_name"
  node "$here/query_check.mjs" "$out/data/runtime/plugin" "$out/query/$case_name" "$out/query-check" "$python"
  mkdir -p "$out/visureach-research"
  git -C "$runtime" archive 53b0310372c3533941e9179b130f5ef70584f4f4 | tar -x -C "$out/visureach-research"
  node "$cr02/amr_bridge.mjs" "$out/visureach-research" "$out/query/$case_name/request.json" "$out/amr" "$python"
}
if [[ "$choice" = one || "$choice" = development || "$choice" = all ]]; then
  experiment development
  engineering
  "$python" -B "$here/regression.py" "$out"
fi
if [[ "$choice" = holdout || "$choice" = all ]]; then experiment holdout; fi
if [[ "$choice" = all ]]; then
  bash "$cr01/prepare.sh" "$panel/data" "$runtime"
  "$python" -B "$here/panel.py" "$panel"
  "$python" -B "$cr01/run.py" "$panel/data" --suite near --modes A C R
  for profile in near scale; do
    "$python" -B "$cr02/runner.py" "$panel" --suite "$profile" --profile "$profile"
    "$python" -B "$here/experiment.py" "$out" "$panel" "$profile"
    "$python" -B "$here/audit.py" "$out" "$panel" "$profile"
    "$python" -B "$here/nomination.py" "$out" "$panel" "$profile"
  done
  "$python" -B "$here/export.py" "$out" "$panel" "$out/export"
  "$python" -B "$here/witness.py" "$out" "$out/export/witnesses"
fi
