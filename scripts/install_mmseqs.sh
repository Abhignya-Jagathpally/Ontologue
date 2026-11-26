#!/usr/bin/env bash
# Installs the official MMseqs2 static Linux x86-64 binary release into the
# exact location scripts/env.sh already expects on PATH:
#   $STORE/bin/mmseqs/bin/mmseqs
# where STORE=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1
#
# Usage: bash scripts/install_mmseqs.sh
# After a successful install (or if already installed), run:
#   source scripts/env.sh
set -euo pipefail

STORE="/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1"
BIN_ROOT="$STORE/bin"
INSTALL_DIR="$BIN_ROOT/mmseqs"
TARGET_BIN="$INSTALL_DIR/bin/mmseqs"
RELEASE_URL="https://github.com/soedinglab/MMseqs2/releases/latest/download/mmseqs-linux-avx2.tar.gz"
MANUAL_URL="https://github.com/soedinglab/MMseqs2/releases"

note_diamond() {
    echo ""
    echo "[note] DIAMOND is a separate, optional secondary homology tool and is NOT"
    echo "       installed by this script (it isn't distributed as a single static"
    echo "       binary as simply as MMseqs2). If you want it, the recommended path"
    echo "       is: conda install -c bioconda diamond"
    echo "       (or this project's own package manager, if it provides one)."
}

# --- Idempotency check -------------------------------------------------
if command -v mmseqs >/dev/null 2>&1; then
    echo "[install_mmseqs] mmseqs already on PATH at: $(command -v mmseqs)"
    echo "[install_mmseqs] version: $(mmseqs version)"
    echo "[install_mmseqs] Add this to your shell: source scripts/env.sh"
    note_diamond
    exit 0
fi

if [ -x "$TARGET_BIN" ] && "$TARGET_BIN" version >/dev/null 2>&1; then
    echo "[install_mmseqs] mmseqs already installed at: $TARGET_BIN"
    echo "[install_mmseqs] version: $("$TARGET_BIN" version)"
    echo "[install_mmseqs] Add this to your shell: source scripts/env.sh"
    note_diamond
    exit 0
fi

# --- Download -----------------------------------------------------------
mkdir -p "$BIN_ROOT"

TMP_TARBALL="$(mktemp -t mmseqs-linux-avx2.XXXXXX.tar.gz)"
cleanup() {
    rm -f "$TMP_TARBALL"
}
trap cleanup EXIT

echo "[install_mmseqs] Downloading MMseqs2 static release from: $RELEASE_URL"

download_ok=0
if command -v curl >/dev/null 2>&1; then
    if curl -fL --retry 3 -o "$TMP_TARBALL" "$RELEASE_URL"; then
        download_ok=1
    fi
elif command -v wget >/dev/null 2>&1; then
    if wget -O "$TMP_TARBALL" "$RELEASE_URL"; then
        download_ok=1
    fi
else
    echo "[install_mmseqs] ERROR: neither curl nor wget is available on this machine." >&2
fi

if [ "$download_ok" -ne 1 ] || [ ! -s "$TMP_TARBALL" ]; then
    echo "[install_mmseqs] ERROR: failed to download MMseqs2 release tarball." >&2
    echo "[install_mmseqs] Network may be unavailable or the release URL may have changed." >&2
    echo "[install_mmseqs] Manual fallback: download the 'mmseqs-linux-avx2.tar.gz' asset" >&2
    echo "[install_mmseqs] yourself from: $MANUAL_URL" >&2
    echo "[install_mmseqs] and extract it into: $BIN_ROOT" >&2
    exit 1
fi

# --- Extract --------------------------------------------------------------
echo "[install_mmseqs] Extracting into: $BIN_ROOT"
if ! tar -xzf "$TMP_TARBALL" -C "$BIN_ROOT"; then
    echo "[install_mmseqs] ERROR: failed to extract $TMP_TARBALL into $BIN_ROOT" >&2
    echo "[install_mmseqs] Manual fallback: download the 'mmseqs-linux-avx2.tar.gz' asset" >&2
    echo "[install_mmseqs] yourself from: $MANUAL_URL" >&2
    exit 1
fi

# --- Verify ----------------------------------------------------------------
if [ ! -x "$TARGET_BIN" ]; then
    echo "[install_mmseqs] ERROR: expected binary not found at: $TARGET_BIN" >&2
    echo "[install_mmseqs] The release archive layout may have changed upstream." >&2
    echo "[install_mmseqs] Manual fallback: download the 'mmseqs-linux-avx2.tar.gz' asset" >&2
    echo "[install_mmseqs] yourself from: $MANUAL_URL and extract it into: $BIN_ROOT" >&2
    exit 1
fi

if ! VERSION_OUTPUT="$("$TARGET_BIN" version 2>&1)"; then
    echo "[install_mmseqs] ERROR: $TARGET_BIN exists but '$TARGET_BIN version' failed:" >&2
    echo "$VERSION_OUTPUT" >&2
    exit 1
fi

echo "[install_mmseqs] Install succeeded."
echo "[install_mmseqs] Binary path: $TARGET_BIN"
echo "[install_mmseqs] Version: $VERSION_OUTPUT"
echo "[install_mmseqs] Add this to your shell: source scripts/env.sh"
note_diamond

exit 0
