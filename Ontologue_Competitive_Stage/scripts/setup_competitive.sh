#!/usr/bin/env bash
set -euo pipefail
# Run from the existing Unified root. No deletion, no overwrite of native repos.
VENDOR=${1:-$PWD/vendor/competitive}
mkdir -p "$VENDOR"
VENDOR=$(cd "$VENDOR" && pwd)
fetch() {
  local url=$1 dst=$2 revision=$3
  if [[ ! -d "$dst/.git" ]]; then
    mkdir -p "$dst"
    git -C "$dst" init
    git -C "$dst" remote add origin "$url"
    git -C "$dst" fetch --depth=1 origin "$revision"
    git -C "$dst" checkout --detach FETCH_HEAD
  fi
  [[ $(git -C "$dst" rev-parse HEAD) == "$revision" ]] || { echo "Wrong revision at $dst" >&2; exit 1; }
  git -C "$dst" diff --quiet HEAD -- || { echo "Modified tracked source at $dst" >&2; exit 1; }
  echo "[native] $dst @ $revision"
}
fetch https://github.com/bio-ontology-research-group/PU-GO.git "$VENDOR/PU-GO" 7e6bce9c27ccf48e5f6860af4a815525032f7d82
fetch https://github.com/Abhignya-Jagathpally/PFA.git "$VENDOR/PFA" 402e7632f6627ae4a96eac759f3fde8484071f80
fetch https://github.com/ZhuLab-Fudan/GOAlpha.git "$VENDOR/GOAlpha" 5d4f035d5033522095bab9f1f7f0794a45b4d9b0
python - "$VENDOR" <<'PY'
import sys, yaml
from pathlib import Path
p=Path('configs/competitive.yaml'); c=yaml.safe_load(p.read_text()); root=Path(sys.argv[1]); cfg=c['competitive']
cfg['pu_repo']=str(root/'PU-GO'); cfg['pfa_repo']=str(root/'PFA'); out=Path('configs/competitive_local.yaml')
if out.exists(): raise SystemExit(f'Refusing to overwrite {out}; use existing config or move it aside')
out.write_text(yaml.safe_dump(c,sort_keys=False)); print('[config]',out)
PY
