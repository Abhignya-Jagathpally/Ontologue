#!/usr/bin/env python3
"""Run DeepGOPlus on the frozen fair panel using local PFA external weights."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import load_panel, verify_panel, work_dirs

DGP_ROOT = Path("/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/deepgoplus")
DGP_SRC = DGP_ROOT / "deepgoplus-src"
DGP_DATA = DGP_ROOT / "data"
PY = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_fair_compare/venv_tf/bin/python")
SCORE_PY = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python")


def mark_queue(method: str, done: bool = True) -> None:
    queue = ROOT / "QUEUE.md"
    text = queue.read_text()
    needle = f"[ ] **{method}**"
    repl = f"[x] **{method}**" if done else needle
    if needle in text:
        queue.write_text(text.replace(needle, repl, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    dirs = work_dirs(cfg)
    out_dir = dirs["root"] / "runs" / "deepgoplus"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "results.tsv"
    # Required assets
    for req in ("model.h5", "terms.pkl", "train_data.pkl", "go.obo"):
        if not (DGP_DATA / req).is_file():
            # go.obo may live next to panel ontology — symlink if missing
            if req == "go.obo" and Path(cfg["ontology"]).is_file():
                (DGP_DATA / "go.obo").symlink_to(cfg["ontology"])
            else:
                raise FileNotFoundError(DGP_DATA / req)
    dmnd = DGP_DATA / "train_data.dmnd"
    if not dmnd.is_file():
        # Build diamond DB from train sequences if fasta-like available
        raise FileNotFoundError(f"Missing {dmnd}; DeepGOPlus needs train_data.dmnd")

    meta = DGP_DATA / "metadata" / "last_release.json"
    if not meta.is_file():
        meta.parent.mkdir(parents=True, exist_ok=True)
        alt = DGP_ROOT / "metadata" / "last_release.json"
        if alt.is_file():
            shutil.copy2(alt, meta)
        else:
            meta.write_text(
                '{"alphas": {"mf": 0.55, "bp": 0.59, "cc": 0.46}, "version": "local"}\n'
            )

    env = os.environ.copy()
    SHADOW = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_fair_compare/vendor_deepgoplus")
    env["PYTHONPATH"] = str(SHADOW) + os.pathsep + str(DGP_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [
        str(PY if PY.is_file() else sys.executable),
        "-m",
        "deepgoplus.main",
        "--data-root",
        str(DGP_DATA) + "/",
        "--in-file",
        str(cfg["queries"]),
        "--out-file",
        str(raw),
        "--threshold",
        "0.01",
        "--batch-size",
        "32",
    ]
    log = dirs["logs"] / "deepgoplus_run.log"
    print("[deepgoplus]", " ".join(cmd), flush=True)
    with log.open("w") as handle:
        proc = subprocess.run(cmd, cwd=str(DGP_SRC), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not raw.is_file():
        raise RuntimeError(f"DeepGOPlus failed rc={proc.returncode}; see {log}")

    dest = dirs["predictions"] / "DeepGOPlus.tsv"
    # results.tsv is typically protein\tGO\tscore already
    n = 0
    with raw.open() as inp, dest.open("w") as out:
        for line in inp:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            if not parts[1].startswith("GO:"):
                continue
            out.write(f"{parts[0]}\t{parts[1]}\t{parts[2]}\n")
            n += 1
    print(f"[deepgoplus] wrote {dest} rows={n:,}", flush=True)
    spy = str(SCORE_PY if SCORE_PY.is_file() else sys.executable)
    subprocess.run(
        [spy, str(ROOT / "scripts/score_tsv.py"), "--config", a.config, "--pred", str(dest), "--method", "DeepGOPlus"],
        check=True,
    )
    subprocess.run([spy, str(ROOT / "scripts/update_leaderboard.py"), "--config", a.config], check=True)
    mark_queue("DeepGOPlus")


if __name__ == "__main__":
    main()
