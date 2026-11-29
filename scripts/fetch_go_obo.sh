#!/usr/bin/env bash
# Idempotent fetch of go-basic.obo into the shared ontologue_phase1 storage
# path. Skips the download if the file already exists and is non-empty, so
# re-running this script is always safe.
set -euo pipefail

GO_OBO_URL="http://purl.obolibrary.org/obo/go/go-basic.obo"
GO_OBO_DIR="/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/go"
GO_OBO_PATH="${GO_OBO_DIR}/go-basic.obo"

mkdir -p "${GO_OBO_DIR}"

if [[ -s "${GO_OBO_PATH}" ]]; then
    echo "[fetch_go_obo] ${GO_OBO_PATH} already exists and is non-empty, skipping download"
else
    if command -v curl >/dev/null 2>&1; then
        echo "[fetch_go_obo] downloading ${GO_OBO_URL} -> ${GO_OBO_PATH} via curl"
        curl -fL -o "${GO_OBO_PATH}" "${GO_OBO_URL}"
    elif command -v wget >/dev/null 2>&1; then
        echo "[fetch_go_obo] downloading ${GO_OBO_URL} -> ${GO_OBO_PATH} via wget"
        wget -O "${GO_OBO_PATH}" "${GO_OBO_URL}"
    else
        echo "[fetch_go_obo] ERROR: neither curl nor wget is available" >&2
        exit 1
    fi
fi

GO_OBO_SIZE="$(du -h "${GO_OBO_PATH}" | cut -f1)"
echo "[fetch_go_obo] file path: ${GO_OBO_PATH}"
echo "[fetch_go_obo] file size: ${GO_OBO_SIZE}"
