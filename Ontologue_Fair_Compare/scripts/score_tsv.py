#!/usr/bin/env python3
"""Score one or more CAFA prediction TSVs with the frozen panel cafaeval settings."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import dump_json, load_panel, sha256, verify_panel, work_dirs


NS_MAP = {
    "molecular_function": "MF",
    "biological_process": "BP",
    "cellular_component": "CC",
}


def cafaeval_cmd(cfg: dict, pred_dir: Path, out_dir: Path) -> list[str]:
    c = cfg["cafaeval"]
    cmd = [
        cfg["cafaeval_bin"],
        cfg["ontology"],
        str(pred_dir),
        cfg["truth"],
        "-ia",
        cfg["ia"],
        "-norm",
        c["norm"],
        "-prop",
        c["prop"],
        "-th_step",
        str(c["th_step"]),
        "-threads",
        str(c["threads"]),
        "-out_dir",
        str(out_dir),
    ]
    if c.get("no_orphans", True):
        cmd.append("-no_orphans")
    return cmd


def summarize_official(evaluation_all: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    report = pd.read_csv(evaluation_all, sep="\t")
    required = {"filename", "ns", "f", "f_w", "s", "s_w"}
    if not required.issubset(report.columns):
        raise ValueError(f"Unexpected cafaeval schema: {sorted(report.columns)}")
    by = (
        report.groupby(["filename", "ns"])
        .agg(Fmax=("f", "max"), IA_Fmax=("f_w", "max"), Smin=("s", "min"), IA_Smin=("s_w", "min"))
        .reset_index()
    )
    means = by.groupby("filename")[["Fmax", "IA_Fmax", "Smin", "IA_Smin"]].mean().reset_index()
    return by, means


def score_prediction(cfg: dict, pred_tsv: Path, method: str) -> dict:
    dirs = work_dirs(cfg)
    staging = dirs["scores"] / method
    pred_dir = staging / "predictions"
    official = staging / "official"
    if staging.exists():
        shutil.rmtree(staging)
    pred_dir.mkdir(parents=True)
    dest = pred_dir / f"{method}.tsv"
    shutil.copy2(pred_tsv, dest)
    # cafaeval needs truth beside? No — truth is separate file arg. Copy panel truth for provenance.
    shutil.copy2(cfg["truth"], staging / "truth.tsv")
    cmd = cafaeval_cmd(cfg, pred_dir, official)
    print("[score]", " ".join(cmd), flush=True)
    log_path = dirs["logs"] / f"score_{method}.log"
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"cafaeval failed for {method}; see {log_path}")
    eval_all = official / "evaluation_all.tsv"
    by, means = summarize_official(eval_all)
    by.to_csv(staging / "official_by_namespace.tsv", sep="\t", index=False)
    means.to_csv(staging / "official_means.tsv", sep="\t", index=False)
    row = means.iloc[0].to_dict()
    meta = {
        "method": method,
        "prediction": str(pred_tsv),
        "prediction_sha256": sha256(pred_tsv),
        "Fmax": float(row["Fmax"]),
        "IA_Fmax": float(row["IA_Fmax"]),
        "Smin": float(row["Smin"]),
        "IA_Smin": float(row["IA_Smin"]),
        "panel_id": cfg["panel_id"],
        "ia_scope": cfg["ia_scope"],
        "sota_established": False,
    }
    dump_json(staging / "result.json", meta)
    print(
        f"[score] {method} Fmax={meta['Fmax']:.6f} IA_Fmax={meta['IA_Fmax']:.6f} "
        f"Smin={meta['Smin']:.6f} IA_Smin={meta['IA_Smin']:.6f}",
        flush=True,
    )
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    ap.add_argument("--pred", help="Prediction TSV path")
    ap.add_argument("--method", help="Method name (filename stem used if omitted)")
    ap.add_argument("--all-imported", action="store_true", help="Score every TSV under work_root/imports")
    a = ap.parse_args()
    cfg = load_panel(a.config)
    verify_panel(cfg)
    if not Path(cfg["cafaeval_bin"]).exists():
        raise FileNotFoundError(cfg["cafaeval_bin"])
    results = []
    if a.all_imported:
        imports = work_dirs(cfg)["imports"]
        for path in sorted(imports.glob("*.tsv")):
            results.append(score_prediction(cfg, path, path.stem))
    else:
        if not a.pred:
            ap.error("--pred required unless --all-imported")
        method = a.method or Path(a.pred).stem
        results.append(score_prediction(cfg, Path(a.pred), method))
    dump_json(work_dirs(cfg)["scores"] / "last_batch.json", results)


if __name__ == "__main__":
    main()
