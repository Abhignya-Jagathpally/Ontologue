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

    Returns {"train", "val", "test", "identity_bins", "identity_bin_per_row",
    "split_method_used", "cluster_leak_repair", "best_hit_train_id"}.
    "identity_bin_per_row" is {"test": [...], "val": [...]} -- one bin-label
    string per row, ordered exactly like "test"/"val"'s row lists (unlike
    "identity_bins", which only carries per-split COUNTS). "best_hit_train_id" is
    {"test": {row_id: best_hit_train_row_id_or_None}, "val": {...}} -- WHICH
    specific train row was each test/val row's best identity hit (not just
    the identity percentage/bin already in "identity_bins"), so a caller can
    look up that neighbor's go_ids for a retrieval baseline
    (pipeline/retrieval_baselines.py). None under the random-fallback split
    (no homology search was run) or for rows with no hit at all.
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
        (
            train_final,
            val_final,
            test_bins,
            val_bins,
            cluster_leak_repair,
            test_best_hit_train_id,
            val_best_hit_train_id,
            test_identity_bin_per_row,
            val_identity_bin_per_row,
        ) = _homology_stratified_split(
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
        # No real identity-stratified split was computed, so there is no
        # meaningful MMseqs2/DIAMOND cluster-leakage notion to audit here --
        # the random fallback path is left completely untouched.
        cluster_leak_repair = {"ran": False, "clusters_purged": 0, "train_rows_removed": 0}
        # Likewise, no best-hit train id is knowable without mmseqs2/diamond
        # -- every row maps to None rather than a fabricated guess.
        test_best_hit_train_id = {row.get("id", f"test{i}"): None for i, row in enumerate(test_rows)}
        val_best_hit_train_id = {row.get("id", f"val{i}"): None for i, row in enumerate(val_final)}
        # No real identity search ran either -- every row's per-row bin is
        # honestly "no_hit" (or the last configured bin name), matching the
        # count dicts built just above by _random_fallback_split.
        placeholder_bin = "no_hit" if "no_hit" in bins else bins[-1]
        test_identity_bin_per_row = [placeholder_bin] * len(test_rows)
        val_identity_bin_per_row = [placeholder_bin] * len(val_final)

    assert len(test_identity_bin_per_row) == len(test_rows), (
        f"identity_bin_per_row['test'] length {len(test_identity_bin_per_row)} != "
        f"len(test_rows) {len(test_rows)} -- would silently misalign scores to rows"
    )
    assert len(val_identity_bin_per_row) == len(val_final), (
        f"identity_bin_per_row['val'] length {len(val_identity_bin_per_row)} != "
        f"len(val_final) {len(val_final)} -- would silently misalign scores to rows"
    )

    print(f"[data_preprocessing] final split sizes: train={len(train_final)} val={len(val_final)} test={len(test_rows)}")
    print(f"[data_preprocessing] test identity-bin counts: {test_bins}")
    print(f"[data_preprocessing] val identity-bin counts (identity to final train): {val_bins}")
    print(f"[data_preprocessing] split method used: {split_method_used}")
    print(f"[data_preprocessing] cluster leak repair: {cluster_leak_repair}")

    return {
        "train": train_final,
        "val": val_final,
        "test": test_rows,
        "identity_bins": {"test": test_bins, "val": val_bins},
        "identity_bin_per_row": {"test": test_identity_bin_per_row, "val": val_identity_bin_per_row},
        "split_method_used": split_method_used,
        "cluster_leak_repair": cluster_leak_repair,
        "best_hit_train_id": {"test": test_best_hit_train_id, "val": val_best_hit_train_id},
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


def _best_hit_train_ids(ids: list, best_hit: dict) -> dict:
    """Map each row id to the "_split_id" of its best-hit TRAIN row, or None
    if it had no hit (e.g. fell in the "no_hit" bin). `best_hit` is one of
    the {query_split_id: train_split_id} dicts returned alongside percent
    identity by _mmseqs_best_identity_with_hits/_diamond_best_identity_with_hits.
    Pure lookup over the ids actually requested, so callers (e.g. retrieval
    baselines) get a dict keyed/ordered exactly like the identity-bin dicts
    already returned by clean_and_split."""
    return {rid: best_hit.get(rid) for rid in ids}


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


def _mmseqs_best_identity(mmseqs_bin: str, query_fasta: Path, target_fasta: Path, work_dir: Path) -> tuple:
    """Best percent identity of each query sequence against the target set, via `mmseqs easy-search`.

    Returns (best_identity, best_hit_id): best_identity is {query: pident_pct}
    as before; best_hit_id is the new parallel dict {query: target_split_id}
    recording WHICH target (train) row achieved that best identity, so
    callers can transfer that row's GO annotations (retrieval baseline).
    """
    tmp_dir = work_dir / f"mmseqs_search_tmp_{query_fasta.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    result_tsv = work_dir / f"mmseqs_search_{query_fasta.stem}.tsv"
    subprocess.run(
        [mmseqs_bin, "easy-search", str(query_fasta), str(target_fasta), str(result_tsv), str(tmp_dir),
         "--format-output", "query,target,pident", "-v", "1"],
        check=True,
    )
    best = {}
    best_hit_id = {}
    with open(result_tsv) as f:
        for line in f:
            query, target, pident = line.strip().split("\t")
            # mmseqs2 easy-search's pident column is already 0-100 (confirmed
            # against this project's own real mmseqs_search_test.tsv output,
            # e.g. "96.000"), NOT a 0-1 fraction -- a stray *100.0 here used
            # to inflate every real hit's identity into the ge80 bin
            # unconditionally (9600%, 9050%, ...), which is why every past
            # run's test/val identity-bin counts showed 0 in lt30/30_50/50_80.
            pident_pct = float(pident)
            if query not in best or pident_pct > best[query]:
                best[query] = pident_pct
                best_hit_id[query] = target
    return best, best_hit_id


def _diamond_best_identity(diamond_bin: str, query_fasta: Path, target_fasta: Path, work_dir: Path) -> tuple:
    """Best percent identity of each query sequence against the target set, via `diamond blastp`.

    Returns (best_identity, best_hit_id); see _mmseqs_best_identity's
    docstring for what best_hit_id carries.
    """
    db_path = work_dir / f"diamond_db_{target_fasta.stem}"
    subprocess.run([diamond_bin, "makedb", "--in", str(target_fasta), "-d", str(db_path)], check=True)
    out_tsv = work_dir / f"diamond_search_{query_fasta.stem}.tsv"
    subprocess.run(
        [diamond_bin, "blastp", "-q", str(query_fasta), "-d", str(db_path), "-o", str(out_tsv),
         "--outfmt", "6", "qseqid", "sseqid", "pident"],
        check=True,
    )
    best = {}
    best_hit_id = {}
    with open(out_tsv) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            query, target, pident = parts[0], parts[1], float(parts[2])  # diamond reports pident in percent already
            if query not in best or pident > best[query]:
                best[query] = pident
                best_hit_id[query] = target
    return best, best_hit_id


def _cluster_rows_for_leak_check(rows: list, mmseqs_bin, diamond_bin, round_dir: Path) -> dict:
    """Cluster `rows` (each must already carry "_split_id") and return member_id -> cluster_rep_id.

    Thin wrapper around the existing `_mmseqs_cluster_ids`/`_diamond_cluster_ids`
    helpers so the leakage-repair loop below can re-cluster a combined
    train+holdout set each round without duplicating the clustering logic.
    """
    round_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = round_dir / "combined.fasta"
    _write_fasta(fasta_path, rows)
    if mmseqs_bin:
        return _mmseqs_cluster_ids(mmseqs_bin, fasta_path, round_dir)
    return _diamond_cluster_ids(diamond_bin, fasta_path, [row["_split_id"] for row in rows], round_dir)


def _purge_train_from_mixed_clusters(train_rows: list, holdout_rows: list, member_to_cluster: dict):
    """Drop train rows whose MMseqs2/DIAMOND cluster also contains a val/test row.

    Policy: if a cluster mixes train with holdout (val/test), drop the *train*
    side and keep holdout intact -- ported from Ontologue-PK's
    split_repair.purge_train_from_mixed_clusters, adapted to this file's
    row-dict + "_split_id" convention instead of record objects with
    ".accession". Returns (kept_train_rows, n_mixed_clusters, n_train_rows_dropped).
    """
    train_ids = {row["_split_id"] for row in train_rows}
    holdout_ids = {row["_split_id"] for row in holdout_rows}

    cluster_splits = {}
    for split_id, cluster_rep in member_to_cluster.items():
        if split_id in train_ids:
            cluster_splits.setdefault(cluster_rep, set()).add("train")
        elif split_id in holdout_ids:
            cluster_splits.setdefault(cluster_rep, set()).add("holdout")

    mixed_reps = {rep for rep, splits in cluster_splits.items() if "train" in splits and "holdout" in splits}
    drop_ids = {
        split_id
        for split_id, cluster_rep in member_to_cluster.items()
        if cluster_rep in mixed_reps and split_id in train_ids
    }

    kept_train = [row for row in train_rows if row["_split_id"] not in drop_ids]
    print(
        f"[data_preprocessing] homology leak repair: mixed_clusters={len(mixed_reps)} "
        f"train_rows_dropped={len(drop_ids)} ({len(train_rows)} -> {len(kept_train)})"
    )
    return kept_train, len(mixed_reps), len(drop_ids)


def _iterative_purge_until_clean(
    train_rows: list, val_rows: list, test_rows: list, mmseqs_bin, diamond_bin, work_dir: Path, max_rounds: int = 10
):
    """Alternate cluster -> purge train from mixed clusters -> re-cluster until
    no train<->holdout cluster leakage remains (or max_rounds is hit).

    Ported from Ontologue-PK's split_repair.iterative_purge_until_clean.
    Returns (repaired_train_rows, total_clusters_purged, total_train_rows_removed).
    """
    holdout_rows = val_rows + test_rows
    current_train = train_rows
    total_clusters_purged = 0
    total_train_removed = 0

    for rnd in range(1, max_rounds + 1):
        print(f"[data_preprocessing] homology leak repair: round {rnd}")
        round_dir = work_dir / f"leak_repair_round_{rnd}"
        member_to_cluster = _cluster_rows_for_leak_check(current_train + holdout_rows, mmseqs_bin, diamond_bin, round_dir)
        current_train, n_mixed, n_dropped = _purge_train_from_mixed_clusters(current_train, holdout_rows, member_to_cluster)
        if n_mixed == 0:
            print(f"[data_preprocessing] homology leak repair: clean after {rnd} round(s)")
            break
        total_clusters_purged += n_mixed
        total_train_removed += n_dropped
    else:
        print(f"[data_preprocessing] WARNING: homology leak repair still found mixed clusters after {max_rounds} rounds -- stopping anyway")

    return current_train, total_clusters_purged, total_train_removed


def _homology_stratified_split(train_rows, test_rows, bins, data_dir, mmseqs_bin, diamond_bin, seed):
    """Carve val out of train by whole homology cluster, then bin test/val by identity to final train.

    Returns (train_final, val_final, test_bin_counts, val_bin_counts,
    cluster_leak_repair, test_best_hit_train_id, val_best_hit_train_id,
    test_identity_bin_per_row, val_identity_bin_per_row). The best_hit_*
    dicts are {row_split_id: best_hit_train_split_id or None} -- WHICH
    train row was each test/val row's best identity hit (None if no hit),
    so a caller can look up that neighbor's go_ids for a retrieval baseline
    (pipeline/retrieval_baselines.py). The *_identity_bin_per_row lists are
    one bin-label string per row, in the same order as test_rows/val_final,
    for pipeline/evaluate.py's score_by_identity_bin / pipeline/blend.py's
    hard_identity_bin_blend.
    """
    work_dir = data_dir / "homology_split_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Canonicalize "id" here, not just the transient "_split_id" -- every
    # downstream consumer of a row's identity (pipeline/feature_extraction.py's
    # protein_ids, pipeline/evaluate.py's train_rows_by_id, this function's
    # own best_hit_train_id dict keys/values) must agree on the SAME string
    # for the SAME row for the whole rest of the pipeline's life. Previously
    # only "_split_id" got this fallback, and it was popped off every row
    # before clean_and_split() returned (see the pop loop below) -- so any
    # row without a real "id" field reverted to row.get("id")=None downstream,
    # while best_hit_train_id's dict still carried the now-orphaned
    # "_split_id" value as its target. Every real row in this project's two
    # HF datasets turned out to lack a usable "id" field (confirmed against
    # the real homology_split_work/*.fasta output: every id is the fallback
    # "train{i}"/"test{i}" form), so this was not a rare edge case -- it
    # silently broke every diamond_transfer lookup, every time.
    for i, row in enumerate(train_rows):
        row["_split_id"] = row.get("id") or f"train{i}"
        row["id"] = row["_split_id"]
    for i, row in enumerate(test_rows):
        row["_split_id"] = row.get("id") or f"test{i}"
        row["id"] = row["_split_id"]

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

    # Leak-repair purge MUST run before train_final_fasta is written and
    # before test/val-vs-train identity is computed -- not after, as this
    # used to be ordered. The purge can remove train rows (any row whose
    # cluster also contains a val/test row), so computing identity/best-hit
    # against the PRE-purge train_final let test/val rows' best_hit_train_id
    # point at train rows that were about to be deleted; by the time a
    # caller (pipeline/retrieval_baselines.py) looked a hit up in the
    # actually-returned (post-purge) train split, it was already gone.
    print(
        f"[data_preprocessing] homology leak repair: auditing MMseqs2/DIAMOND cluster leakage "
        f"between train ({len(train_final)}) and val+test ({len(val_final) + len(test_rows)}) -- "
        "the 49-cluster-leaky repair ported from Ontologue-PK"
    )
    train_before_repair = len(train_final)
    repair_work_dir = work_dir / "leak_repair"
    train_final, clusters_purged, train_rows_removed = _iterative_purge_until_clean(
        train_final, val_final, test_rows, mmseqs_bin, diamond_bin, repair_work_dir
    )
    print(
        f"[data_preprocessing] homology leak repair: removed {train_rows_removed} train rows "
        f"from {clusters_purged} mixed clusters"
    )
    if train_before_repair > 0 and (train_rows_removed / train_before_repair) > 0.5:
        print(
            f"[data_preprocessing] WARNING: homology leak repair removed "
            f"{train_rows_removed}/{train_before_repair} "
            f"({train_rows_removed / train_before_repair:.0%}) of train -- this is an unusually "
            "large fraction. NOT capping this removal: the leakage is real and must be reported, "
            "not hidden. Investigate the upstream data/clustering before trusting this split."
        )
    cluster_leak_repair = {
        "ran": True,
        "clusters_purged": clusters_purged,
        "train_rows_removed": train_rows_removed,
    }

    # NOW write train_final_fasta from the actually-final (post-purge)
    # train_final, and compute test/val-vs-train identity against it --
    # the best_hit_train_id values this produces name rows that really are
    # still in train_final by the time clean_and_split() returns.
    val_fasta = work_dir / "val.fasta"
    train_final_fasta = work_dir / "train_final.fasta"
    _write_fasta(val_fasta, val_final)
    _write_fasta(train_final_fasta, train_final)

    tool = "mmseqs2" if mmseqs_bin else "diamond"
    print(f"[data_preprocessing] computing test-vs-train and val-vs-train identity with {tool}")
    if mmseqs_bin:
        test_best, test_best_hit_id = _mmseqs_best_identity(mmseqs_bin, test_fasta, train_final_fasta, work_dir)
        val_best, val_best_hit_id = _mmseqs_best_identity(mmseqs_bin, val_fasta, train_final_fasta, work_dir)
    else:
        test_best, test_best_hit_id = _diamond_best_identity(diamond_bin, test_fasta, train_final_fasta, work_dir)
        val_best, val_best_hit_id = _diamond_best_identity(diamond_bin, val_fasta, train_final_fasta, work_dir)

    test_bin_counts = _bin_counts([r["_split_id"] for r in test_rows], test_best, bins)
    val_bin_counts = _bin_counts([r["_split_id"] for r in val_final], val_best, bins)

    # Per-row identity-bin labels, in test_rows'/val_final's own order (NOT
    # some other iteration order) -- pipeline/evaluate.py's score_by_identity_bin
    # and pipeline/blend.py's hard_identity_bin_blend need a per-row array
    # aligned 1:1 with each split's final row list/score-matrix rows.
    test_identity_bin_per_row = [_bin_for_identity(test_best.get(r["_split_id"]), bins) for r in test_rows]
    val_identity_bin_per_row = [_bin_for_identity(val_best.get(r["_split_id"]), bins) for r in val_final]
    assert len(test_identity_bin_per_row) == len(test_rows)
    assert len(val_identity_bin_per_row) == len(val_final)

    # Record WHICH train row was each test/val row's best hit (its
    # "_split_id"), not just the identity percentage/bin, so a caller can
    # transfer that neighbor's go_ids as a retrieval baseline
    # (pipeline/retrieval_baselines.py). None when the row had no hit at all
    # (would land in the "no_hit" bin above).
    test_best_hit_train_id = _best_hit_train_ids([r["_split_id"] for r in test_rows], test_best_hit_id)
    val_best_hit_train_id = _best_hit_train_ids([r["_split_id"] for r in val_final], val_best_hit_id)

    for row in train_final + val_final + test_rows:
        row.pop("_split_id", None)

    return (
        train_final,
        val_final,
        test_bin_counts,
        val_bin_counts,
        cluster_leak_repair,
        test_best_hit_train_id,
        val_best_hit_train_id,
        test_identity_bin_per_row,
        val_identity_bin_per_row,
    )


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
