#!/usr/bin/env python3
"""Matched GO-GPT v2 (published ep75 term sets) vs locked Ontologue on BioReason-Pro 2."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from datasets import load_dataset

DATASET = "wanglab/bioreason-pro-v2"
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}
EPOCH = 75


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--revision", required=True)
    p.add_argument("--bioreason2", required=True, help="prepare_bioreason2 output dir")
    p.add_argument("--ontologue", required=True, help="predict_locked output dir")
    p.add_argument("--ontology", required=True)
    p.add_argument("--ia", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Output exists: {out}")
    out.mkdir(parents=True)
    bio = Path(args.bioreason2)
    ont = Path(args.ontologue)

    man = json.loads((bio / "manifest.json").read_text())
    if man["revision"] != args.revision:
        raise SystemExit("BioReason revision mismatch")

    preds = load_dataset(
        DATASET, "proteins_extra_preds", split="test", revision=args.revision
    )
    if len(preds) != man["n_proteins"]:
        raise SystemExit(f"GO-GPT preds n={len(preds)} != {man['n_proteins']}")

    # Published predictions are unordered term sets without calibrated scores.
    # Export as binary 1.000 for descriptive cafaeval only.
    gogpt_dir = out / "predictions"
    gogpt_dir.mkdir()
    gogpt_path = gogpt_dir / "gogpt-ep75.tsv"
    n_rows = 0
    with gogpt_path.open("w") as handle:
        for row in preds:
            pid = row["protein_id"]
            terms = set()
            for aspect in ("mf", "bp", "cc"):
                values = row.get(f"go_{aspect}_gogpt_ep{EPOCH}") or []
                for term in values:
                    if term and term not in ROOTS:
                        terms.add(term)
            for term in sorted(terms):
                handle.write(f"{pid}\t{term}\t1.000\n")
                n_rows += 1

    # Side-by-side official evaluation directory: both methods, same truth
    joint = out / "joint_predictions"
    joint.mkdir()
    winner = json.loads((ont / "status.json").read_text())["winner"]
    ont_pred = next((ont / "predictions").glob("*.tsv"))
    shutil.copy2(ont_pred, joint / f"ontologue-{winner}.tsv")
    shutil.copy2(gogpt_path, joint / "gogpt-ep75.tsv")
    shutil.copy2(bio / "truth.tsv", out / "truth.tsv")

    cmd = [
        "cafaeval",
        args.ontology,
        str(joint),
        str(out / "truth.tsv"),
        "-ia",
        args.ia,
        "-norm",
        "cafa",
        "-prop",
        "max",
        "-no_orphans",
        "-th_step",
        "0.01",
        "-threads",
        "8",
        "-out_dir",
        str(out / "official"),
    ]
    print("[compare]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    summary = {
        "benchmark": "wanglab/bioreason-pro-v2 proteins_extra/test",
        "revision": args.revision,
        "n_proteins": man["n_proteins"],
        "gogpt_checkpoint": f"ep{EPOCH}",
        "gogpt_score_policy": "binary 1.000 on published term sets (no calibrated probabilities)",
        "ontologue_winner": winner,
        "ontologue_pred_sha256": digest(ont_pred),
        "gogpt_pred_sha256": digest(gogpt_path),
        "gogpt_pred_rows": n_rows,
        "scope": "matched cohort descriptive comparison; temporal fairness NOT established; not SOTA",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
