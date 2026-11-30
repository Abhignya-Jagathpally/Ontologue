#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config=${1:?Pass YAML configuration}; run=${2:?Pass a new run directory}; stage=${3:-develop}
mkdir -p "$(dirname "$run")"
log="${run}.${stage}.log"
if [[ -e "$log" ]]; then echo "Refusing to overwrite $log" >&2; exit 1; fi
python -u main.py --config "$config" --run "$run" --stage "$stage" 2>&1 | tee "$log"
