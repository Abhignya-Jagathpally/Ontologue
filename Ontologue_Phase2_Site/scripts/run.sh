#!/usr/bin/env bash
# Launch the Phase II Ontologue_Research site without touching the live HiGO-R2 app.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${1:-$ROOT/configs/serve.yaml}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7861}"
DEVICE="${DEVICE:-}"
PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "[phase2] python=$PYTHON config=$CONFIG host=$HOST port=$PORT"
echo "[phase2] live HiGO-R2 site is not modified; default port 7861 avoids colliding with 7860"

ARGS=(--config "$CONFIG" --host "$HOST" --port "$PORT" --load)
if [[ -n "$DEVICE" ]]; then
  ARGS+=(--device "$DEVICE")
fi

exec "$PYTHON" -m webapp "${ARGS[@]}"
