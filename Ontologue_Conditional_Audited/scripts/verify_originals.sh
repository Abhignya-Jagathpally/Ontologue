#!/usr/bin/env bash
set -euo pipefail
REPO=$(realpath "${1:?Path to original Git repository}")
DEST=${2:?New destination for verified copies}
REV=9801c5b679c4000febfaf1d972a2ba45af35727a
git -C "$REPO" cat-file -e "$REV^{commit}"
test ! -e "$DEST" || { echo "Destination already exists: $DEST" >&2; exit 1; }
mkdir -p "$DEST"
while read -r expected name; do
    actual=$(git -C "$REPO" rev-parse "$REV:$name")
    test "$actual" = "$expected" || { echo "Original blob changed: $name" >&2; exit 1; }
    git -C "$REPO" show "$REV:$name" > "$DEST/$name"
    test "$(git hash-object "$DEST/$name")" = "$expected"
    echo "$name verified $expected"
done <<'EOF'
627dd0909e5d1b2c3bc8a57da33aac721ae9bb6e goal.md
87b1b121dd4a0ccafec7577a828274dc4a1ae08c bib.txt
ceea7cb72ffb222377015138dabdb12419805dd0 ectended_Data_Table.txt
EOF
sha256sum "$DEST"/*
