#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ONTOLOGUE_RUNTIME:?Set existing Ontologue_Unified runtime}"
: "${ONTOLOGUE_WORK:?Set approved writable work directory}"
mkdir -p "$ONTOLOGUE_WORK"
export PYTHONUNBUFFERED=1
python -u pipeline.py "$@" 2>&1 | tee "$ONTOLOGUE_WORK/refinement-$(date -u +%Y%m%dT%H%M%SZ).console.log"
