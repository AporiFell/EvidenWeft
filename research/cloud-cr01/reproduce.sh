#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?Pass an absolute output directory outside the checkouts}
plugin=${2:?Pass the VisuReach checkout}
suite=${3:-pilot}
python=${CR01_PYTHON:-python3.12}
[ "${out#/}" != "$out" ] || { echo 'Output directory must be absolute' >&2; exit 2; }
case "$suite" in
  pilot|core|frozen|independent|controls|screen|all) ;;
  *) echo "Unknown suite: $suite" >&2; exit 2;;
esac
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash "$here/prepare.sh" "$out" "$plugin"
"$python" -B "$here/protocol.py" verify
if [ "$suite" = all ]; then
  "$python" -B "$here/fixture.py" "$out" --suite all
  modes=(A B C T D M R)
elif [ "$suite" = screen ]; then
  "$python" -B "$here/fixture.py" "$out" --suite pilot
  "$python" -B "$here/fixture.py" "$out" --suite all
  "$python" -B "$here/suites.py" "$out"
  modes=(A)
elif [ "$suite" = controls ]; then
  "$python" -B "$here/fixture.py" "$out" --suite pilot
  "$python" -B "$here/controls.py" "$out"
  modes=(A C)
else
  case "$suite" in
    pilot) partition=pilot; modes=(A B C T D M R);;
    core) partition=development; modes=(A B C T D M R);;
    frozen) partition=regression; modes=(A C M R);;
    independent) partition=holdout; modes=(A C M R);;
  esac
  "$python" -B "$here/fixture.py" "$out" --suite "$partition"
  "$python" -B "$here/suites.py" "$out"
fi
"$python" -B "$here/run.py" "$out" --suite "$suite" --modes "${modes[@]}"
"$python" -B "$here/evaluate.py" select "$out" --suite "$suite"
"$python" -B "$here/evaluate.py" score "$out" --suite "$suite"
