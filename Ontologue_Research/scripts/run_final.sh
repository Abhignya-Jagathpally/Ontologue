#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ONTOLOGUE_RUNTIME:?Set to existing Ontologue_Unified runtime containing configs and runs}"
: "${ONTOLOGUE_WORK:?Set to approved writable storage directory}"
mkdir -p "$ONTOLOGUE_WORK"
export PYTHONUNBUFFERED=1
python -u historical_main.py --config configs/final.yaml "$@" 2>&1 | tee "$ONTOLOGUE_WORK/final-$(date -u +%Y%m%dT%H%M%SZ).console.log"
