#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "${1:?Specify existing Ontologue git root}" && pwd)"
revision=$(git -C "$repo" rev-parse HEAD)
[[ "$revision" == 9801c5b679c4000febfaf1d972a2ba45af35727a ]] || { echo "Expected audited master revision, got $revision; use standalone package or review integration manually" >&2; exit 1; }
[[ -z $(git -C "$repo" status --porcelain -- main.py) ]] || { echo 'Root main.py changed; preserve changes first' >&2; exit 1; }
for path in contemporary ontologue_final engine historical_main.py configs/research.yaml configs/final.yaml scripts/run.sh scripts/run_final.sh scripts/bundle.sh ONTOLOGUE_RESEARCH.md research/canonical_evidence tests/test_contemporary.py tests/test_final.py legacy/phase1_main.py; do
  [[ ! -e "$repo/$path" ]] || { echo "Refusing overwrite: $repo/$path" >&2; exit 1; }
done
mkdir -p "$repo"/{legacy,configs,scripts,research,tests}
cp "$repo/main.py" "$repo/legacy/phase1_main.py"
cp "$src/main.py" "$src/historical_main.py" "$repo/"
cp -r "$src/contemporary" "$src/ontologue_final" "$src/engine" "$repo/"
cp "$src/configs/research.yaml" "$src/configs/final.yaml" "$repo/configs/"
cp "$src/scripts/run.sh" "$src/scripts/run_final.sh" "$src/scripts/bundle.sh" "$repo/scripts/"
cp "$src/README.md" "$repo/ONTOLOGUE_RESEARCH.md"
cp -r "$src/research" "$repo/research/canonical_evidence"
cp "$src/tests/test_contemporary.py" "$src/tests/test_final.py" "$repo/tests/"
echo 'Installed. Review git diff. Original goal, bibliography and extended table unchanged.'
