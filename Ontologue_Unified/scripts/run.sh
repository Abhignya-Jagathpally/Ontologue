#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
if [[ $# -lt 3 ]]; then echo 'usage: scripts/run.sh CONFIG STAGE OUTPUT [additional main.py flags]'; exit 2; fi
cfg=$1; stage=$2; output=$3; shift 3
mkdir -p "$(dirname "$output")"
python -u main.py --config "$cfg" --stage "$stage" --out "$output" "$@" 2>&1 | tee "$output.console.log"
