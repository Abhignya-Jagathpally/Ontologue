#!/usr/bin/env bash
set -euo pipefail
RUN=$(realpath "${1:?run folder}")
DEST="${2:-${RUN}.report.tar.gz}"
# Never transfer partial large prediction files; preserve original hashes.
tar -czf "$DEST" -C "$RUN" --exclude='*.pt' --exclude='*.npy' --exclude='*.npz' --exclude='predictions' --exclude='alignment' --exclude='native-parity' --exclude='biological_evidence' --exclude='context' .
tar -tzf "$DEST" >/dev/null
sha256sum "$DEST"
