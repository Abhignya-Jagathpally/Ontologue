#!/usr/bin/env python3
"""Import Tier-0 contemporary-01 prediction TSVs into the fair-compare workdir."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import dump_json, load_panel, sha256, verify_panel, work_dirs

TIER0 = (
    "dgpro-max.tsv",
    "dgpro.tsv",
    "sharp.tsv",
    "embedding.tsv",
    "semantic.tsv",
    "semantic-shuffled.tsv",
    "gogpt-ep75.tsv",
)


def fasta_ids(path: Path) -> set[str]:
    ids = set()
    with path.open() as f:
        for line in f:
            if line.startswith(">"):
                ids.add(line[1:].split()[0])
    return ids


def pred_ids(path: Path) -> set[str]:
    ids = set()
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            ids.add(line.split("\t")[0])
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    dirs = work_dirs(cfg)
    qids = fasta_ids(Path(cfg["queries"]))
    print(f"[import] panel proteins={len(qids):,}", flush=True)
    src = Path(cfg["tier0_predictions_dir"])
    report = []
    for name in TIER0:
        src_path = src / name
        if not src_path.exists():
            report.append({"file": name, "status": "missing"})
            print(f"[import] MISSING {name}", flush=True)
            continue
        dest = dirs["imports"] / name
        shutil.copy2(src_path, dest)
        # Also stage under predictions/ for clarity
        shutil.copy2(src_path, dirs["predictions"] / name)
        pids = pred_ids(dest)
        overlap = len(pids & qids)
        meta = {
            "file": name,
            "status": "imported",
            "sha256": sha256(dest),
            "pred_proteins": len(pids),
            "overlap_with_queries": overlap,
            "extra_ids": len(pids - qids),
            "missing_ids": len(qids - pids),
        }
        report.append(meta)
        print(
            f"[import] {name} sha={meta['sha256'][:12]}… proteins={meta['pred_proteins']:,} "
            f"overlap={overlap:,} missing={meta['missing_ids']:,}",
            flush=True,
        )
    dump_json(dirs["imports"] / "import_manifest.json", {"panel_id": cfg["panel_id"], "files": report})
    print(f"[import] wrote {dirs['imports'] / 'import_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
