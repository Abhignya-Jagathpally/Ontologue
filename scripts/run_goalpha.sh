#!/usr/bin/env bash
# Ontologue-GOAlpha: lock → dense floor → sparse route → claim snapshot
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/venv/bin/activate
cd "$ROOT"
LOG=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/logs
mkdir -p "$LOG"
python -u scripts/lock_test_split.py full | tee "$LOG/lock_test_split.log"
python -u scripts/score_knn_by_identity_bin.py full | tee "$LOG/knn_dense_floor.log"
python -u scripts/unified_table_coverage.py full | tee "$LOG/unified_table.log"
python -u scripts/smoke_sparse_rag.py --max-blind 48 | tee "$LOG/smoke_sparse_rag.log"
python -u scripts/eval_sparse_route_full.py | tee "$LOG/eval_sparse_route_full.log"
echo "[run_goalpha] done — see phase1_goalpha_sparse_rag/CLAIM_SNAPSHOT.json"
