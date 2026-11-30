#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:?usage: scripts/run.sh CONFIG RUN [develop|external]}"
run="${2:?provide a new run directory for development}"
stage="${3:-develop}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$(dirname "$run")"
python -u main.py --config "$config" --run "$run" --stage "$stage" 2>&1 | tee "${run}.${stage}.log"
