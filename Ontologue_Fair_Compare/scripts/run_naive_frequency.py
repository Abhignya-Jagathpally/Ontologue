#!/usr/bin/env python3
"""Naive frequency control: assign training-term frequencies to every query protein.

Frequencies estimated from DeepGOPlus train_data.pkl prop_annotations (not from the
diagnostic panel truth — avoids test leakage).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import load_panel, verify_panel, work_dirs

TRAIN_PKL = Path("/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/deepgoplus/data/train_data.pkl")
SCORE_PY = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    ap.add_argument("--min-freq", type=float, default=0.01)
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    dirs = work_dirs(cfg)

    import pandas as pd

    df = pd.read_pickle(TRAIN_PKL)
    counts: Counter[str] = Counter()
    n = 0
    for row in df.itertuples():
        props = getattr(row, "prop_annotations") or []
        n += 1
        for g in props:
            if str(g).startswith("GO:"):
                counts[str(g)] += 1
    freqs = {g: c / n for g, c in counts.items() if c / n >= a.min_freq}
    print(f"[naive] train_n={n:,} terms_kept={len(freqs):,} min_freq={a.min_freq}", flush=True)

    # Query IDs from fasta
    qids = []
    for line in Path(cfg["queries"]).read_text().splitlines():
        if line.startswith(">"):
            qids.append(line[1:].split()[0])

    dest = dirs["predictions"] / "NaiveFrequency.tsv"
    with dest.open("w") as out:
        for q in qids:
            for g, f in freqs.items():
                out.write(f"{q}\t{g}\t{f:.6f}\n")
    print(f"[naive] wrote {dest} rows={len(qids)*len(freqs):,}", flush=True)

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
            "NaiveFrequency",
        ],
        check=True,
    )
    subprocess.run([spy, str(ROOT / "scripts/update_leaderboard.py"), "--config", a.config], check=True)


if __name__ == "__main__":
    main()
