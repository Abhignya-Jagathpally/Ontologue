#!/usr/bin/env python3
"""Run InterLabelGO+ on the frozen fair panel. Tag: label_leakage_risk."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import load_panel, verify_panel, work_dirs

ILG = Path("/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/InterLabelGO/InterLabelGO+")
PY = Path("/home/aj0486@students.ad.unt.edu/PFA/bin/python")
SCORE_PY = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    dirs = work_dirs(cfg)
    out_dir = dirs["root"] / "runs" / "interlabelgo"
    out_dir.mkdir(parents=True, exist_ok=True)

    # fair-esm (Alphabet API) must precede evolutionary-scale `esm` 3.x on PYTHONPATH
    fair_esm = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_fair_compare/vendor_fair_esm")
    env = os.environ.copy()
    env.setdefault("TORCH_HOME", str(Path.home() / ".cache" / "torch"))
    env.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    path_parts = [str(fair_esm), str(ILG)]
    if env.get("PYTHONPATH"):
        path_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    cmd = [
        str(PY if PY.is_file() else sys.executable),
        str(ILG / "predict.py"),
        "-w",
        str(out_dir),
        "-f",
        str(cfg["queries"]),
        "--use_gpu",
        "-top",
        "500",
        "-t",
        "16",
    ]
    log = dirs["logs"] / "interlabelgo_run.log"
    print("[ilg]", " ".join(cmd), flush=True)
    with log.open("w") as handle:
        proc = subprocess.run(cmd, cwd=str(ILG), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)

    candidates = list(out_dir.rglob("InterLabelGO+.tsv")) + list(out_dir.rglob("InterLabelGO.tsv"))
    if proc.returncode != 0 or not candidates:
        raise RuntimeError(f"InterLabelGO+ failed rc={proc.returncode}; see {log}; preds={candidates}")
    raw = max(candidates, key=lambda p: p.stat().st_size)
    dest = dirs["predictions"] / "InterLabelGO+.tsv"
    n = 0
    with raw.open() as inp, dest.open("w") as out:
        for line in inp:
            parts = line.strip().split("\t")
            if len(parts) < 3 or not parts[1].startswith("GO:"):
                continue
            out.write(f"{parts[0]}\t{parts[1]}\t{parts[2]}\n")
            n += 1
    print(f"[ilg] wrote {dest} rows={n:,} from {raw}", flush=True)
    spy = str(SCORE_PY if SCORE_PY.is_file() else sys.executable)
    # score_tsv may accept --tag; if not, update_leaderboard picks up method name
    subprocess.run(
        [
            spy,
            str(ROOT / "scripts/score_tsv.py"),
            "--config",
            a.config,
            "--pred",
            str(dest),
            "--method",
            "InterLabelGO+",
        ],
        check=True,
    )
    # Ensure leakage tag on leaderboard row
    lb = ROOT / "leaderboard.tsv"
    if lb.is_file():
        lines = []
        for line in lb.read_text().splitlines():
            if line.startswith("InterLabelGO+\t") and "label_leakage_risk" not in line:
                parts = line.split("\t")
                # tag column is typically index 6
                if len(parts) > 6:
                    parts[6] = "label_leakage_risk"
                    line = "\t".join(parts)
            lines.append(line)
        lb.write_text("\n".join(lines) + "\n")
    subprocess.run([spy, str(ROOT / "scripts/update_leaderboard.py"), "--config", a.config], check=True)
    q = ROOT / "QUEUE.md"
    text = q.read_text()
    q.write_text(
        text.replace(
            "[ ] **InterLabelGO+**",
            "[x] **InterLabelGO+** (scored; tag `label_leakage_risk`)",
            1,
        )
    )


if __name__ == "__main__":
    main()
