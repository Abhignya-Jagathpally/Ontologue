#!/usr/bin/env bash
# One-command Ontologue Phase I runner (HiGO-R3).
# Usage: bash scripts/run.sh small|full [--stop-after data|homology|embed|train|eval|all]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/env.sh"
SCENARIO="${1:?usage: run.sh small|full}"
shift || true
echo "[run] scenario=$SCENARIO extra=$*"
exec python "$ROOT/main.py" --scenario "$SCENARIO" "$@"
