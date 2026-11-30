#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CONFIG=${1:?configuration YAML}
PREPARED=${2:?prepared dataset}
CACHE=${3:?feature cache}
OUT=${4:?new output directory}
ENCODER=${5:-esm650}
DEVICE=${6:-cuda}
mkdir -p "$(dirname "$OUT")"
python -u scripts/competitive_stage.py --config "$CONFIG" --prepared "$PREPARED" --cache "$CACHE" --encoder "$ENCODER" --stage preflight --device "$DEVICE"
python -u scripts/competitive_stage.py --config "$CONFIG" --prepared "$PREPARED" --cache "$CACHE" --encoder "$ENCODER" --stage embed --device "$DEVICE"
python -u scripts/competitive_stage.py --config "$CONFIG" --prepared "$PREPARED" --cache "$CACHE" --encoder "$ENCODER" --stage fit --device "$DEVICE" --out "$OUT"
