"""Clean the loaded datasets and split them with a homology-aware method.

Flat function module (no classes), print-instrumented at every step per this
project's style (see pipeline/config.py, main.py). The proven split
methodology (research_workspace/GUARDRAILS.md, "What actually worked") is
MMseqs2/DIAMOND homology-aware, identity-bin-stratified splitting: an earlier
naive split was found cluster-leaky and had to be repaired. We reuse that
method here when the binaries are available, and fall back to a clearly
printed simple random/dedup split -- never a silent stand-in -- when they are
not installed on this machine.
"""
from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

from pipeline.config import log

import ast

# Not present in configs/base.yaml, so documented here instead: fraction of
# train rows (by whole homology cluster) held out as validation.
VAL_FRACTION = 0.1
# Identity threshold used to self-cluster train sequences before carving out
# val, chosen to match the "lt30" bin boundary in configs/base.yaml -- below
# 30% identity, two proteins are conventionally treated as non-homologous.
CLUSTER_MIN_SEQ_ID = 0.30


def clean_and_split(raw: dict, cfg: dict) -> dict:
    """Dedupe, drop malformed rows, then split train/val/test by sequence identity.

    Returns {"train", "val", "test", "identity_bins", "split_method_used"}.
    """
    if raw.get("synthetic"):
        print(
            "[data_preprocessing] WARNING: input is the SYNTHETIC placeholder dataset "
            "(raw['synthetic']=True) -- counts below are for pipeline smoke-testing only"
        )

    split_cfg = cfg["data"]["split"]
    bins = split_cfg["identity_bins"]
    data_dir = Path(cfg["data"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    train_rows = list(raw["train"])
    test_rows = list(raw["test"])
    print(f"[data_preprocessing] raw train rows: {len(train_rows)}")
    print(f"[data_preprocessing] raw test rows: {len(test_rows)}")

    train_rows = _dedupe_sequences(train_rows, "train")
    test_rows = _dedupe_sequences(test_rows, "test")

    train_rows = _drop_malformed(train_rows, "train")
    test_rows = _drop_malformed(test_rows, "test")

    mmseqs_bin = shutil.which("mmseqs")
    diamond_bin = shutil.which("diamond")

    if mmseqs_bin or diamond_bin:
        tool, tool_path = ("mmseqs2", mmseqs_bin) if mmseqs_bin else ("diamond", diamond_bin)
        log("data_preprocessing", f"found {tool} at {tool_path} -- using homology-aware identity-bin-stratified split")
        train_final, val_final, test_bins, val_bins = _homology_stratified_split(
            train_rows, test_rows, bins, data_dir, mmseqs_bin, diamond_bin, seed=cfg["seed"]
        )
        split_method_used = "mmseqs2_identity_stratified"
    else:
        print(
            "[data_preprocessing] WARNING: neither `mmseqs` nor `diamond` found on PATH -- "
            "falling back to a SIMPLE RANDOM/DEDUP split. This does NOT check homology "
            "leakage between train/val. Install MMseqs2 or DIAMOND for the rigorous "
            "identity-stratified split described in research_workspace/GUARDRAILS.md."
        )
        train_final, val_final, test_bins, val_bins = _random_fallback_split(
            train_rows, len(test_rows), bins, seed=cfg["seed"]
        )
        split_method_used = "random_fallback"

    print(f"[data_preprocessing] final split sizes: train={len(train_final)} val={len(val_final)} test={len(test_rows)}")
    print(f"[data_preprocessing] test identity-bin counts: {test_bins}")
    print(f"[data_preprocessing] val identity-bin counts (identity to final train): {val_bins}")
    print(f"[data_preprocessing] split method used: {split_method_used}")

    return {
        "train": train_final,
        "val": val_final,
        "test": test_rows,
        "identity_bins": {"test": test_bins, "val": val_bins},
        "split_method_used": split_method_used,
    }


def _dedupe_sequences(rows: list, name: str) -> list:
    """Drop rows whose "sequence" field exactly matches an earlier row."""
    seen = set()
    kept = []
    for row in rows:
        seq = row.get("sequence")
        if seq in seen:
            continue
        seen.add(seq)
        kept.append(row)
    removed = len(rows) - len(kept)
    print(f"[data_preprocessing] {name}: removed {removed} exact-duplicate sequences ({len(rows)} -> {len(kept)})")
    return kept


def _normalize_go_ids(value) -> list | None:
    """Return a clean list of GO id strings, or None if the field is unusable.

    wanglab/gogpt-training-data stores "go_ids" as a real list column, but
    wanglab/bioreason-pro-test-data stores the same field as a Python-repr
    string (e.g. "['GO:0003674', ...]") instead -- a real schema mismatch
    between the two datasets, not a hypothetical one (checked directly
    against both on 2026-11-22). Handle both shapes here so every row that
    reaches the rest of the pipeline has an actual list.
    """
    if isinstance(value, list):
        return value or None
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
        return parsed if isinstance(parsed, list) and parsed else None
    return None


def _drop_malformed(rows: list, name: str) -> list:
    """Drop rows with a missing/empty sequence or missing/empty GO id list.

    Normalizes "go_ids" in place (see _normalize_go_ids) so every kept row
    carries a real Python list, regardless of which dataset it came from.
    """
    kept = []
    for row in rows:
        seq = row.get("sequence")
        go_ids = _normalize_go_ids(row.get("go_ids"))
        if not seq or not isinstance(seq, str):
            continue
        if go_ids is None:
            continue
        row["go_ids"] = go_ids
        kept.append(row)
    dropped = len(rows) - len(kept)
    print(f"[data_preprocessing] {name}: dropped {dropped} rows with malformed/missing fields ({len(rows)} -> {len(kept)})")
    return kept


def _bin_for_identity(identity_pct, bin_names: list) -> str:
    """Map a percent identity (0-100, or None for "no hit") to one of bin_names."""
    if identity_pct is None:
        return "no_hit" if "no_hit" in bin_names else bin_names[-1]
    for name in bin_names:
        if name == "no_hit":
            continue
        if name.startswith("lt"):
            if identity_pct < float(name[2:]):
                return name
        elif name.startswith("ge"):
            if identity_pct >= float(name[2:]):
                return name
        elif "_" in name:
            lo, hi = (float(part) for part in name.split("_"))
            if lo <= identity_pct < hi:
                return name
    return bin_names[-1]


def _bin_counts(ids: list, best_identity: dict, bin_names: list) -> dict:
    counts = {name: 0 for name in bin_names}
    for rid in ids:
        counts[_bin_for_identity(best_identity.get(rid), bin_names)] += 1
    return counts


def _write_fasta(path: Path, rows: list, id_key: str = "_split_id") -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(f">{row[id_key]}\n{row['sequence']}\n")


def _mmseqs_cluster_ids(mmseqs_bin: str, fasta_path: Path, work_dir: Path) -> dict:
    """Cluster sequences with `mmseqs easy-cluster`; returns member_id -> cluster_rep_id."""
    tmp_dir = work_dir / "mmseqs_cluster_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prefix = work_dir / "mmseqs_cluster"
    subprocess.run(
        [mmseqs_bin, "easy-cluster", str(fasta_path), str(prefix), str(tmp_dir),
         "--min-seq-id", str(CLUSTER_MIN_SEQ_ID), "-v", "1"],
        check=True,
    )
    member_to_cluster = {}
    with open(f"{prefix}_cluster.tsv") as f:
        for line in f:
            rep, member = line.strip().split("\t")
            member_to_cluster[member] = rep
    return member_to_cluster


def _diamond_cluster_ids(diamond_bin: str, fasta_path: Path, ids: list, work_dir: Path) -> dict:
    """Approximate clustering via DIAMOND all-vs-all search + union-find above CLUSTER_MIN_SEQ_ID."""
    db_path = work_dir / "diamond_self_db"
    subprocess.run([diamond_bin, "makedb", "--in", str(fasta_path), "-d", str(db_path)], check=True)
    out_tsv = work_dir / "diamond_self_result.tsv"
    subprocess.run(
        [diamond_bin, "blastp", "-q", str(fasta_path), "-d", str(db_path), "-o", str(out_tsv),
         "--outfmt", "6", "qseqid", "sseqid", "pident"],
        check=True,
    )
    parent = {rid: rid for rid in ids}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    threshold_pct = CLUSTER_MIN_SEQ_ID * 100.0
    with open(out_tsv) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            q, t, pident = parts[0], parts[1], float(parts[2])
            if q != t and pident >= threshold_pct:
                union(q, t)
    return {rid: find(rid) for rid in ids}


def _mmseqs_best_identity(mmseqs_bin: str, query_fasta: Path, target_fasta: Path, work_dir: Path) -> dict:
    """Best percent identity of each query sequence against the target set, via `mmseqs easy-search`."""
    tmp_dir = work_dir / f"mmseqs_search_tmp_{query_fasta.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    result_tsv = work_dir / f"mmseqs_search_{query_fasta.stem}.tsv"
    subprocess.run(
        [mmseqs_bin, "easy-search", str(query_fasta), str(target_fasta), str(result_tsv), str(tmp_dir),
         "--format-output", "query,target,pident", "-v", "1"],
        check=True,
    )
    best = {}
    with open(result_tsv) as f:
        for line in f:
            query, _target, pident = line.strip().split("\t")
            pident_pct = float(pident) * 100.0  # mmseqs reports pident as a 0-1 fraction
            if query not in best or pident_pct > best[query]:
                best[query] = pident_pct
    return best


def _diamond_best_identity(diamond_bin: str, query_fasta: Path, target_fasta: Path, work_dir: Path) -> dict:
    """Best percent identity of each query sequence against the target set, via `diamond blastp`."""
    db_path = work_dir / f"diamond_db_{target_fasta.stem}"
    subprocess.run([diamond_bin, "makedb", "--in", str(target_fasta), "-d", str(db_path)], check=True)
    out_tsv = work_dir / f"diamond_search_{query_fasta.stem}.tsv"
    subprocess.run(
        [diamond_bin, "blastp", "-q", str(query_fasta), "-d", str(db_path), "-o", str(out_tsv),
         "--outfmt", "6", "qseqid", "sseqid", "pident"],
        check=True,
    )
    best = {}
    with open(out_tsv) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            query, _target, pident = parts[0], parts[1], float(parts[2])  # diamond reports pident in percent already
            if query not in best or pident > best[query]:
                best[query] = pident
    return best


def _homology_stratified_split(train_rows, test_rows, bins, data_dir, mmseqs_bin, diamond_bin, seed):
    """Carve val out of train by whole homology cluster, then bin test/val by identity to final train."""
    work_dir = data_dir / "homology_split_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(train_rows):
        row["_split_id"] = row.get("id") or f"train{i}"
    for i, row in enumerate(test_rows):
        row["_split_id"] = row.get("id") or f"test{i}"

    train_fasta = work_dir / "train.fasta"
    test_fasta = work_dir / "test.fasta"
    _write_fasta(train_fasta, train_rows)
    _write_fasta(test_fasta, test_rows)

    print(f"[data_preprocessing] clustering {len(train_rows)} train sequences to carve a leakage-free val set")
    if mmseqs_bin:
        member_to_cluster = _mmseqs_cluster_ids(mmseqs_bin, train_fasta, work_dir)
    else:
        member_to_cluster = _diamond_cluster_ids(diamond_bin, train_fasta, [r["_split_id"] for r in train_rows], work_dir)

    clusters = sorted(set(member_to_cluster.values()))
    rng = random.Random(seed)
    rng.shuffle(clusters)
    n_val_clusters = max(1, int(round(len(clusters) * VAL_FRACTION)))
    val_cluster_set = set(clusters[:n_val_clusters])
    print(f"[data_preprocessing] {len(clusters)} train clusters -> {n_val_clusters} assigned to val (no cluster split across train/val)")

    train_final, val_final = [], []
    for row in train_rows:
        cluster = member_to_cluster.get(row["_split_id"], row["_split_id"])
        (val_final if cluster in val_cluster_set else train_final).append(row)
    print(f"[data_preprocessing] homology-aware carve-out: train={len(train_final)} val={len(val_final)}")

    val_fasta = work_dir / "val.fasta"
    train_final_fasta = work_dir / "train_final.fasta"
    _write_fasta(val_fasta, val_final)
    _write_fasta(train_final_fasta, train_final)

    tool = "mmseqs2" if mmseqs_bin else "diamond"
    print(f"[data_preprocessing] computing test-vs-train and val-vs-train identity with {tool}")
    if mmseqs_bin:
        test_best = _mmseqs_best_identity(mmseqs_bin, test_fasta, train_final_fasta, work_dir)
        val_best = _mmseqs_best_identity(mmseqs_bin, val_fasta, train_final_fasta, work_dir)
    else:
        test_best = _diamond_best_identity(diamond_bin, test_fasta, train_final_fasta, work_dir)
        val_best = _diamond_best_identity(diamond_bin, val_fasta, train_final_fasta, work_dir)

    test_bin_counts = _bin_counts([r["_split_id"] for r in test_rows], test_best, bins)
    val_bin_counts = _bin_counts([r["_split_id"] for r in val_final], val_best, bins)

    for row in train_final + val_final + test_rows:
        row.pop("_split_id", None)

    return train_final, val_final, test_bin_counts, val_bin_counts


def _random_fallback_split(train_rows: list, test_count: int, bins: list, seed: int):
    """Simple random split of train into train/val, no homology awareness.

    Identity to train is unknown without mmseqs2/diamond, so every row is
    reported under "no_hit" (or the last configured bin name) rather than
    silently guessed at.
    """
    rng = random.Random(seed)
    shuffled = train_rows[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * VAL_FRACTION)))
    val_final = shuffled[:n_val]
    train_final = shuffled[n_val:]
    print(f"[data_preprocessing] random fallback split: train={len(train_final)} val={len(val_final)} (val_fraction={VAL_FRACTION}, seed={seed})")

    placeholder_bin = "no_hit" if "no_hit" in bins else bins[-1]
    val_bin_counts = {name: 0 for name in bins}
    val_bin_counts[placeholder_bin] = len(val_final)
    test_bin_counts = {name: 0 for name in bins}
    test_bin_counts[placeholder_bin] = test_count
    print(f"[data_preprocessing] identity-to-train bins not computed (no mmseqs2/diamond); all rows bucketed under '{placeholder_bin}'")

    return train_final, val_final, test_bin_counts, val_bin_counts
