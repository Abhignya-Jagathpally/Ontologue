#!/usr/bin/env bash
# Source this before running main.py: `source scripts/env.sh`
# Sets up the project venv + mmseqs2 on PATH. Everything heavy lives on
# /mnt/storage, not the home disk -- see research_workspace/design_notes/.
STORE="/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1"
export PATH="$STORE/bin/mmseqs/bin:$PATH"
export PATH="$STORE/bin/diamond:$PATH"
export PIP_CACHE_DIR="$STORE/pip_cache"
# Set HF cache env vars before the Python interpreter starts, so they are
# already in the process environment for every subsequent import of
# huggingface_hub/transformers -- setting os.environ later in-process (e.g.
# inside pipeline/baselines_gogpt.py's load_gogpt_predictor()) does NOT work
# because huggingface_hub resolves its cache-dir constants at first import,
# which happens much earlier (pipeline/esm_encoder.py at Stage 2). Must match
# configs/phase1.yaml's data.cache_dir byte-for-byte.
export HF_HOME="$STORE/hf_cache"
export HF_HUB_CACHE="$STORE/hf_cache"
export HUGGINGFACE_HUB_CACHE="$STORE/hf_cache"
export TRANSFORMERS_CACHE="$STORE/hf_cache"
source "$STORE/venv/bin/activate"
echo "[env] venv active: $(which python)"
echo "[env] mmseqs: $(which mmseqs)"
