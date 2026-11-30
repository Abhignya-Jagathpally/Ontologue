#!/usr/bin/env bash
# Local /loop sentinel every 10 minutes for fair GO compare.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_fair_compare/logs/loop.console.log
PY=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python
mkdir -p "$(dirname "$LOG")"
echo "[loop] starting fair_compare interval=600s root=$ROOT" | tee -a "$LOG"
while true; do
  sleep 600
  MSG='AGENT_LOOP_TICK_fair_compare {"prompt":"Advance Ontologue_Fair_Compare: read verification/NEXT_TICK.md and QUEUE.md; pick next queued model; reuse checkpoints; infer or import on frozen panel; score with cafaeval; update leaderboard.tsv; stay outside Ontologue_Research; mark QUEUE item done or blocked."}'
  echo "$MSG" | tee -a "$LOG"
  # Best-effort local handler (skips if inference already running)
  if [ -x "$PY" ]; then
    "$PY" "$ROOT/scripts/handle_tick.py" >>"$LOG" 2>&1 || true
  fi
done
