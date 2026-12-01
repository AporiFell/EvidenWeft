#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
scratch=${1:?Pass an absolute output directory outside the repositories}
plugin=${2:?Pass the VisuReach checkout}
history=5574ccdae650d66c6c9a3977960c28120fcae67d
release=2f17ed1264834245d5c634ecf30baaf47f4996d4
git -C "$repo" cat-file -e "$history^{commit}"
git -C "$plugin" cat-file -e "$release^{commit}"
test "$(git -C "$plugin" rev-parse "$release:plugin")" = 042988e533dbb4a3c4afd947ab16d9fc857bc922
mkdir -p "$scratch/history" "$scratch/runtime"
git -C "$repo" archive "$history" | tar -x -C "$scratch/history"
git -C "$plugin" archive "$release" plugin | tar -x -C "$scratch/runtime"
