#!/usr/bin/env python3
"""Run HiGO-R2 (cafa6.predict_r2) on the frozen fair panel."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import load_panel, verify_panel, work_dirs

PFA = Path("/home/aj0486@students.ad.unt.edu/PFA/cafa6")
PY = Path("/home/aj0486@students.ad.unt.edu/PFA/bin/python")
SCORE_PY = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    ap.add_argument("--taxon", type=int, default=9606, help="default NCBI taxon when OX= absent")
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    dirs = work_dirs(cfg)
    out_dir = dirs["root"] / "runs" / "higo-r2"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PFA / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    cmd = [
        str(PY if PY.is_file() else sys.executable),
        "-m",
        "cafa6.predict_r2",
        "--fasta",
        str(cfg["queries"]),
        "--taxon",
        str(a.taxon),
        "--out",
        str(out_dir),
    ]
    log = dirs["logs"] / "higo_r2_run.log"
    print("[higo]", " ".join(cmd), flush=True)
    with log.open("w") as handle:
        proc = subprocess.run(cmd, cwd=str(PFA), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)
    pred = out_dir / "predictions.tsv"
    if proc.returncode != 0 or not pred.is_file():
        raise RuntimeError(f"HiGO-R2 failed rc={proc.returncode}; see {log}")

    dest = dirs["predictions"] / "HiGO-R2.tsv"
    n = 0
    with pred.open() as inp, dest.open("w") as out:
        header = True
        for line in inp:
            if header and ("protein" in line.lower() or "go_term" in line.lower()):
                header = False
                # try parse header columns
                cols = [c.strip().lower() for c in line.strip().split("\t")]
                if "protein" in cols and ("go_term" in cols or "go" in cols):
                    continue
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            pid, go, score = parts[0], parts[1], parts[2]
            if not go.startswith("GO:"):
                continue
            out.write(f"{pid}\t{go}\t{score}\n")
            n += 1
    print(f"[higo] wrote {dest} rows={n:,}", flush=True)
    spy = str(SCORE_PY if SCORE_PY.is_file() else sys.executable)
    subprocess.run(
        [spy, str(ROOT / "scripts/score_tsv.py"), "--config", a.config, "--pred", str(dest), "--method", "HiGO-R2"],
        check=True,
    )
    subprocess.run([spy, str(ROOT / "scripts/update_leaderboard.py"), "--config", a.config], check=True)
    q = ROOT / "QUEUE.md"
    text = q.read_text()
    q.write_text(text.replace("[ ] **HiGO-R2**", "[x] **HiGO-R2**", 1))


if __name__ == "__main__":
    main()
