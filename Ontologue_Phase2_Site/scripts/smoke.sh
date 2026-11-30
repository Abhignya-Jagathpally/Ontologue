#!/usr/bin/env bash
# CPU-only smoke: parse/validate + HTML routes without loading GPU weights.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" - <<'PY'
from fastapi.testclient import TestClient
from webapp import app as appmod

# Do not load the heavy research model for HTML smoke.
appmod.STATE["engine"] = None
client = TestClient(appmod.app)
r = client.get("/")
assert r.status_code == 200 and "Ontologue" in r.text and "Research" in r.text
assert "SOTA established: false" in r.text or "SOTA is not established" in r.text
h = client.get("/health")
assert h.status_code == 200 and h.json()["sota_established"] is False
print("[phase2 smoke] HTML/health OK; model load skipped")
PY
