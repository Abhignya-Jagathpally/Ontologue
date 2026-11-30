#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
: "${ONTOLOGUE_WORK:?Set approved storage location}"
mkdir -p "$ONTOLOGUE_WORK"
python -u main.py "$@" 2>&1 | tee "$ONTOLOGUE_WORK/conditional-$(date -u +%Y%m%dT%H%M%S)-$$.log"
