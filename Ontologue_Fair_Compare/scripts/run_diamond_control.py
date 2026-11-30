#!/usr/bin/env python3
"""Cheap DIAMONDScore control from contemporary-01 diamond hits + DeepGOPlus train GO.

Hits are query→subject with pident; subjects mapped via UniProt accessions in
train_data.pkl. Score = pident/100 (max over hits carrying each GO term).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import load_panel, verify_panel, work_dirs

HITS = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_research/runs/contemporary-01/external/evidence/diamond/hits.tsv"
)
TRAIN_PKL = Path("/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/deepgoplus/data/train_data.pkl")
SCORE_PY = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python")


def load_annotations_by_accession(pkl: Path) -> dict[str, set[str]]:
    import pandas as pd

    df = pd.read_pickle(pkl)
    ann: dict[str, set[str]] = {}
    for row in df.itertuples():
        props = set(getattr(row, "prop_annotations") or [])
        props = {g for g in props if str(g).startswith("GO:")}
        if not props:
            continue
        accessions = str(getattr(row, "accessions") or "")
        for acc in accessions.replace(",", ";").split(";"):
            acc = acc.strip()
            if not acc:
                continue
            # keep first accession token (strip versions)
            acc = acc.split()[0]
            if acc in ann:
                ann[acc] |= props
            else:
                ann[acc] = set(props)
        # also index by proteins id
        prot = str(getattr(row, "proteins") or "")
        if prot:
            ann.setdefault(prot, set()).update(props)
    return ann


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    dirs = work_dirs(cfg)
    if not HITS.is_file():
        raise FileNotFoundError(HITS)

    print("[diamond] loading train annotations by accession...", flush=True)
    ann = load_annotations_by_accession(TRAIN_PKL)
    print(f"[diamond] accession keys={len(ann):,}", flush=True)

    best: dict[tuple[str, str], float] = {}
    n_hits = n_mapped = 0
    with HITS.open() as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            q, s, pident = parts[0], parts[1], float(parts[2])
            n_hits += 1
            terms = ann.get(s) or ann.get(s.split("-")[0])
            if not terms:
                continue
            n_mapped += 1
            score = max(0.0, min(1.0, pident / 100.0))
            for go in terms:
                key = (q, go)
                if score > best.get(key, 0.0):
                    best[key] = score

    dest = dirs["predictions"] / "DIAMONDScore.tsv"
    with dest.open("w") as out:
        for (q, go), sc in sorted(best.items()):
            out.write(f"{q}\t{go}\t{sc:.4f}\n")
    print(
        f"[diamond] hits={n_hits:,} mapped_hits={n_mapped:,} pred_rows={len(best):,} -> {dest}",
        flush=True,
    )
    if not best:
        raise RuntimeError("DIAMONDScore produced zero predictions")

    spy = str(SCORE_PY if SCORE_PY.is_file() else sys.executable)
    subprocess.run(
        [
            spy,
            str(ROOT / "scripts/score_tsv.py"),
            "--config",
            a.config,
            "--pred",
            str(dest),
            "--method",
            "DIAMONDScore",
        ],
        check=True,
    )
    subprocess.run([spy, str(ROOT / "scripts/update_leaderboard.py"), "--config", a.config], check=True)
    q = ROOT / "QUEUE.md"
    text = q.read_text()
    text2 = text.replace(
        "[ ] **Naive / BLAST-best-hit / DIAMONDScore**",
        "[x] **Naive / BLAST-best-hit / DIAMONDScore** (DIAMONDScore scored)",
        1,
    )
    if text2 != text:
        q.write_text(text2)


if __name__ == "__main__":
    main()
