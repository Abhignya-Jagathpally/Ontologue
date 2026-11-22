#!/usr/bin/env bash
# Source this before running main.py: `source scripts/env.sh`
# Sets up the project venv + mmseqs2 on PATH. Everything heavy lives on
# /mnt/storage, not the home disk -- see research_workspace/design_notes/.
STORE="/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1"
export PATH="$STORE/bin/mmseqs/bin:$PATH"
export PIP_CACHE_DIR="$STORE/pip_cache"
source "$STORE/venv/bin/activate"
echo "[env] venv active: $(which python)"
echo "[env] mmseqs: $(which mmseqs)"
