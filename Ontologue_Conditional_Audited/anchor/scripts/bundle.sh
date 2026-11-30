#!/usr/bin/env bash
set -euo pipefail
run=$(realpath "${1:?Specify run directory}")
[[ -d "$run" ]]
output="${run%/}-report.tar.gz"
[[ ! -e "$output" ]] || { echo "Refusing overwrite: $output" >&2; exit 1; }
cd "$run"
# Avoid prediction payloads, sequence files, embeddings, and weights; preserve metrics and provenance.
find . -type f \( -name '*.json' -o -name 'official_means.tsv' -o -name 'official_by_namespace.tsv' -o -name 'evaluation_all.tsv' -o -name '*.log' \) ! -path './features/*' ! -path '*/features/*' ! -path '*/cluster/*' ! -name 'model_lock.json' -print0 | tar --null -T - -czf "$output"
tar -tzf "$output" >/dev/null
sha256sum "$output"
ls -lh "$output"
