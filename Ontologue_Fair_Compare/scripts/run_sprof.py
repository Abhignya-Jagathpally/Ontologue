#!/usr/bin/env python3
"""Run SPROF-GO on the frozen fair panel (chunked; SPROF caps at 5000 seqs)."""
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

SPROF_ROOT = Path("/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/SPROF-GO")
# Patched copy: transformers>=5 removed batch_encode_plus on T5Tokenizer
PREDICT = ROOT / "vendor" / "sprof_predict.py"
MAX_CHUNK = 4900  # below SPROF MAX_INPUT_SEQ=5000


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    pid, seq = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if pid is not None:
                records.append((pid, "".join(seq)))
            pid = line[1:].split()[0]
            seq = []
        else:
            seq.append(line.strip())
    if pid is not None:
        records.append((pid, "".join(seq)))
    return records


def write_fasta(records: list[tuple[str, str]], path: Path) -> None:
    # SPROF process_fasta treats every letter-starting line as a new sequence,
    # so sequences must be single-line (same as contemporary-01 queries.fasta).
    with path.open("w") as out:
        for pid, seq in records:
            out.write(f">{pid}\n{seq}\n")


def convert_all_preds(raw: Path, dest_handle) -> int:
    """Convert SPROF *_all_preds.txt dense format to CAFA TSV rows."""
    lines = raw.read_text().splitlines()
    # Header: GO term id and name: / MF: / ids / names / BP: / ... / CC: / ...
    go_lists: dict[str, list[str]] = {}
    i = 0
    while i < len(lines) and lines[i].strip() != "":
        line = lines[i].strip()
        if line in ("MF:", "BP:", "CC:"):
            ns = line[:-1]
            i += 1
            go_lists[ns] = [t.strip() for t in lines[i].split(";") if t.strip().startswith("GO:")]
            i += 1  # skip name line
            continue
        i += 1
    # skip blank after header
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    n = 0
    while i < len(lines):
        pid = lines[i].strip()
        i += 1
        if not pid:
            continue
        for ns in ("MF", "BP", "CC"):
            if i >= len(lines) or lines[i].strip() != f"{ns}:":
                raise RuntimeError(f"Expected {ns}: for {pid} at line {i}")
            i += 1
            scores = [s.strip() for s in lines[i].split(";")]
            i += 1
            terms = go_lists[ns]
            if len(scores) != len(terms):
                raise RuntimeError(
                    f"{pid} {ns}: score count {len(scores)} != term count {len(terms)}"
                )
            for term, sc in zip(terms, scores):
                try:
                    val = float(sc)
                except ValueError:
                    continue
                if val <= 0.0:
                    continue
                dest_handle.write(f"{pid}\t{term}\t{val}\n")
                n += 1
        while i < len(lines) and lines[i].strip() == "":
            i += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    if not PREDICT.is_file():
        raise FileNotFoundError(PREDICT)
    dirs = work_dirs(cfg)
    out_dir = dirs["root"] / "runs" / "sprof-go"
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta = Path(cfg["queries"])
    records = read_fasta(fasta)
    print(f"[sprof] {len(records)} sequences; chunk_size={MAX_CHUNK}", flush=True)

    # Inference needs sentencepiece (PFA env); scoring uses unified venv.
    infer_py = Path("/home/aj0486@students.ad.unt.edu/PFA/bin/python")
    if not infer_py.is_file():
        infer_py = Path(sys.executable)
    score_py = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python")
    if not score_py.is_file():
        score_py = Path(sys.executable)
    log = dirs["logs"] / "sprof_run.log"
    raw_parts: list[Path] = []
    with log.open("w") as handle:
        for ci in range(0, len(records), MAX_CHUNK):
            chunk = records[ci : ci + MAX_CHUNK]
            cdir = out_dir / f"chunk_{ci // MAX_CHUNK:02d}"
            cdir.mkdir(parents=True, exist_ok=True)
            cfasta = cdir / "queries.fasta"
            write_fasta(chunk, cfasta)
            cmd = [
                str(infer_py),
                str(PREDICT),
                "--fasta",
                str(cfasta),
                "--outpath",
                str(cdir) + "/",
                "--feat_bs",
                "4",
                "--pred_bs",
                "8",
            ]
            if not a.no_gpu:
                cmd.append("--gpu")
            handle.write(f"$ {' '.join(cmd)}\n")
            handle.flush()
            print(f"[sprof] chunk {ci // MAX_CHUNK}: {len(chunk)} seqs -> {cdir}", flush=True)
            env = dict(**{k: v for k, v in __import__("os").environ.items()})
            env["PYTHONPATH"] = str(SPROF_ROOT / "script") + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
            )
            proc = subprocess.run(
                cmd,
                cwd=str(SPROF_ROOT / "script"),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            cand = list(cdir.glob("*_all_preds.txt"))
            # predict.py prints format errors but often exits 0 — require artifacts
            if proc.returncode != 0 or not cand:
                raise RuntimeError(
                    f"SPROF chunk failed rc={proc.returncode} preds={cand}; see {log}"
                )
            raw_parts.append(cand[0])

    dest = dirs["predictions"] / "SPROF-GO.tsv"
    total = 0
    with dest.open("w") as out:
        for raw in raw_parts:
            total += convert_all_preds(raw, out)
    print(f"[sprof] wrote {dest} rows={total:,}", flush=True)
    if total == 0:
        raise RuntimeError("SPROF conversion produced zero rows")

    subprocess.run(
        [
            str(score_py),
            str(ROOT / "scripts" / "score_tsv.py"),
            "--config",
            a.config,
            "--pred",
            str(dest),
            "--method",
            "SPROF-GO",
        ],
        check=True,
    )
    subprocess.run(
        [str(score_py), str(ROOT / "scripts" / "update_leaderboard.py"), "--config", a.config],
        check=True,
    )
    # Mark QUEUE item done
    queue = ROOT / "QUEUE.md"
    text = queue.read_text()
    text2 = text.replace(
        "[ ] **SPROF-GO**",
        "[x] **SPROF-GO**",
        1,
    )
    if text2 != text:
        queue.write_text(text2)
    # Update registry
    reg = ROOT / "registry" / "models.tsv"
    lines = []
    for line in reg.read_text().splitlines():
        if line.startswith("SPROF-GO\t"):
            parts = line.split("\t")
            parts[1] = "scored"
            parts[2] = "scored"
            lines.append("\t".join(parts))
        else:
            lines.append(line)
    reg.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
