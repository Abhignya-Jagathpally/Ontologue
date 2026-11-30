#!/usr/bin/env bash
set -euo pipefail
SRC="${1:?usage: bundle.sh <run-dir>}"
DEST="${2:-logs_results_final}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/$DEST"
mkdir -p "$OUT"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
bundle="$OUT/bundle-$stamp"
mkdir -p "$bundle"
# Compact artifacts only
find "$SRC" -maxdepth 3 \( \
  -name '*.json' -o -name '*.tsv' -o -name '*.md' -o -name '*.log' -o -name '*.txt' -o -name '*.console.log' \
\) ! -path '*/features/*' ! -path '*/prepared/cluster/*' -print0 |
  while IFS= read -r -d '' f; do
    rel="${f#$SRC/}"
    mkdir -p "$bundle/$(dirname "$rel")"
    cp -a "$f" "$bundle/$rel"
  done
# Checkpoint metadata without giant tensors if present as sidecar
if [[ -f "$SRC/fit/hierarchy_refinement.pt" ]]; then
  mkdir -p "$bundle/fit"
  cp -a "$SRC/fit/hierarchy_refinement.pt" "$bundle/fit/" 2>/dev/null || true
fi
printf '%s\n' "bundled=$(date -u -Iseconds)" "source=$SRC" "sota_established=false" >"$bundle/BUNDLE.txt"
echo "Wrote $bundle"
