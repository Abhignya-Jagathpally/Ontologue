#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ONTOLOGUE_RUNTIME:?Set the existing Unified runtime}"
: "${ONTOLOGUE_WORK:?Set approved writable project/scratch storage}"
mkdir -p "$ONTOLOGUE_WORK"
export PYTHONUNBUFFERED=1
python -u main.py "$@" 2>&1 | tee "$ONTOLOGUE_WORK/ontologue-$(date -u +%Y%m%dT%H%M%SZ).console.log"
