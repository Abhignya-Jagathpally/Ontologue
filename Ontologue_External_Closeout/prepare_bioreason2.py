#!/usr/bin/env python3
"""Prepare BioReason-Pro 2 proteins_extra/test (6,112) for locked Ontologue inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset

DATASET = "wanglab/bioreason-pro-v2"
CONFIG = "proteins_extra"
SPLIT = "test"
EXPECTED_N = 6112
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}
ASPECT_COLS = {
    "MF": "go_mf",
    "BP": "go_bp",
    "CC": "go_cc",
}


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def as_terms(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        if value.startswith("["):
            import ast

            value = ast.literal_eval(value)
        else:
            return [value]
    return [str(t) for t in value if t]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--revision", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=False)

    print(f"[prepare] loading {DATASET} config={CONFIG} split={SPLIT} rev={args.revision}")
    ds = load_dataset(DATASET, CONFIG, split=SPLIT, revision=args.revision)
    if len(ds) != EXPECTED_N:
        raise SystemExit(f"Expected {EXPECTED_N} proteins, got {len(ds)}")

    fasta = out / "queries.fasta"
    truth = out / "truth.tsv"
    meta = out / "proteins.jsonl"
    scored_path = out / "scored_aspects.tsv"

    n_labels = 0
    with fasta.open("w") as ff, truth.open("w") as ft, meta.open("w") as fm, scored_path.open("w") as fs:
        fs.write("protein_id\taspects\n")
        for row in ds:
            pid = row["protein_id"]
            seq = row["sequence"]
            if not pid or not seq:
                raise SystemExit(f"Missing id/sequence for row: {pid!r}")
            ff.write(f">{pid}\n{seq}\n")
            aspects = list(row.get("scored_aspects") or [])
            fs.write(f"{pid}\t{','.join(aspects)}\n")
            labels: set[str] = set()
            for aspect in aspects:
                col = ASPECT_COLS[aspect]
                for term in as_terms(row.get(col)):
                    if term not in ROOTS:
                        labels.add(term)
            # Fall back to go_ids if aspect columns empty but scored
            if not labels:
                for term in as_terms(row.get("go_ids")):
                    if term not in ROOTS:
                        labels.add(term)
            for term in sorted(labels):
                ft.write(f"{pid}\t{term}\n")
                n_labels += 1
            record = {
                "protein_id": pid,
                "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
                "length": len(seq),
                "organism": row.get("organism"),
                "taxid": row.get("taxid"),
                "scored_aspects": aspects,
                "n_labels": len(labels),
            }
            fm.write(json.dumps(record) + "\n")

    manifest = {
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "revision": args.revision,
        "n_proteins": EXPECTED_N,
        "n_truth_pairs": n_labels,
        "files": {
            "queries.fasta": digest_file(fasta),
            "truth.tsv": digest_file(truth),
            "proteins.jsonl": digest_file(meta),
            "scored_aspects.tsv": digest_file(scored_path),
        },
        "scope": "BioReason-Pro 2 proteins_extra/test; not Ontologue historical audit",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[prepare] wrote {EXPECTED_N} sequences; truth pairs={n_labels:,}")
    print(f"[prepare] manifest -> {out/'manifest.json'}")


if __name__ == "__main__":
    main()
