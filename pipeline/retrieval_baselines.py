"""Homology priors + knn transfer (absorbed from v2_homology) — MMseqs2 kNN priors + residue conservation.

Produces:
  - easy-search hits (query→train) with pident/bits
  - identity bins (7-bin scheme matching PFA HiGO / compare_paper)
  - bitscore-weighted GO transfer priors p_knn ∈ [0,1]^{N×T} per namespace
  - per-residue conservation scores from aligned homolog columns
    (ectended_Data_Table §2; UniProt conserved_site remains a weak seed only)

GUARDRAILS: reuse MMseqs2 homology transfer (what worked); do not invent a
new ortholog channel. Conservation is an aux / ablation signal, not assumed
Fmax lift.
"""
from __future__ import annotations

import json
import math
import pickle
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from pipeline.config import log
from pipeline.data_loading import DataBundle, Split, fasta_dir

NS_LIST = ("MFO", "BPO", "CCO")
AA = "ACDEFGHIKLMNOPQRSTUVWYX"
AA_IDX = {a: i for i, a in enumerate(AA)}

# Canonical 7-bin scheme (PFA RESEARCH_PLAN / HiGO identity strata).
IDENT_BINS = ("no_hit", "<30", "30-50", "50-80", "80-95", "95-99.9", "100")


@dataclass
class HomologyBundle:
    """Cached homology artefacts for one DataBundle cache_key."""
    hits: Dict[str, List[Tuple[str, float, float]]]  # q -> [(t, pident, bits), ...]
    best_pident: Dict[str, float]  # q -> max pident (0 if no hit)
    best_hit: Dict[str, Optional[str]]
    identity_bin: Dict[str, str]
    priors: Dict[str, Dict[str, sp.csr_matrix]]  # ns -> split_name -> csr (N×T)
    conservation: Dict[str, np.ndarray]  # protein_id -> (L,) float32 in [0,1]
    meta: dict = field(default_factory=dict)


def identity_bin(pident: float) -> str:
    x = float(pident)
    if x <= 0:
        return "no_hit"
    if x < 30:
        return "<30"
    if x < 50:
        return "30-50"
    if x < 80:
        return "50-80"
    if x < 95:
        return "80-95"
    if x < 100:
        return "95-99.9"
    return "100"


def _mmseqs_bin(cfg: dict) -> str:
    path = cfg.get("homology", {}).get("mmseqs_bin") or shutil.which("mmseqs")
    if not path or not Path(path).exists():
        raise FileNotFoundError(
            f"mmseqs binary not found (cfg homology.mmseqs_bin={path!r}). "
            "source scripts/env.sh first."
        )
    return str(path)


def _easy_search(
    mmseqs: str,
    query_fa: Path,
    target_fa: Path,
    out_tsv: Path,
    work: Path,
    *,
    sensitivity: float,
    evalue: float,
    max_hits: int,
    threads: int,
    with_aln: bool,
) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / f"tmp_{query_fa.stem}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    fmt = "query,target,pident,bits,evalue,qcov"
    if with_aln:
        fmt += ",qstart,qend,qaln,taln"
    cmd = [
        mmseqs, "easy-search", str(query_fa), str(target_fa), str(out_tsv), str(tmp),
        "-s", str(sensitivity), "-e", str(evalue), "--max-seqs", str(max_hits),
        "--threads", str(threads),
        "--format-output", fmt,
        "-v", "1",
    ]
    print(f"[homology] MMseqs2 easy-search: q={query_fa.name} t={target_fa.name} "
          f"s={sensitivity} e={evalue} max_seqs={max_hits} threads={threads} aln={with_aln}")
    subprocess.run(cmd, check=True)
    n = sum(1 for _ in open(out_tsv))
    print(f"[homology] wrote {out_tsv} ({n} hit rows)")
    return out_tsv


def _parse_hits(tsv: Path, exclude_self: bool = True) -> Dict[str, List[Tuple[str, float, float]]]:
    hits: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    n_self = 0
    with open(tsv) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            q, t, pident, bits = parts[0], parts[1], float(parts[2]), float(parts[3])
            if exclude_self and q == t:
                n_self += 1
                continue
            hits[q].append((t, pident, bits))
    # keep highest-bits first
    for q in hits:
        hits[q].sort(key=lambda x: -x[2])
    print(f"[homology] parsed hits for {len(hits)} queries "
          f"(excluded {n_self} self-hits)")
    return dict(hits)


def _parse_aln_conservation(
    tsv: Path,
    sequences: Dict[str, str],
    *,
    min_pident: float = 30.0,
    exclude_self: bool = True,
) -> Dict[str, np.ndarray]:
    """Shannon conservation in [0,1] per residue from aligned homolog columns.

    For each query position covered by ≥1 hit with pident≥min_pident, score =
    1 - H/log(|AA|), where H is Shannon entropy over observed non-gap residues
    in the aligned targets (including the query residue once). Uncovered
    positions stay 0.
    """
    # q -> pos -> Counter of AAs
    col: Dict[str, Dict[int, Counter]] = defaultdict(lambda: defaultdict(Counter))
    n_rows = 0
    with open(tsv) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            q, t, pident = parts[0], parts[1], float(parts[2])
            if exclude_self and q == t:
                continue
            if pident < min_pident:
                continue
            try:
                qstart = int(parts[6])
                qaln, taln = parts[8], parts[9]
            except (ValueError, IndexError):
                continue
            if len(qaln) != len(taln):
                continue
            # seed query residue into column once per query (lazy)
            qseq = sequences.get(q)
            if qseq is None:
                continue
            pos = qstart - 1  # 0-based along query (gaps in qaln do not advance)
            for qa, ta in zip(qaln, taln):
                if qa == "-":
                    continue
                if 0 <= pos < len(qseq):
                    # include query AA once: handled after aggregation
                    if ta != "-":
                        col[q][pos][ta.upper()] += 1
                pos += 1
            n_rows += 1
    out: Dict[str, np.ndarray] = {}
    log_aa = math.log(20.0)
    for q, seq in sequences.items():
        L = len(seq)
        scores = np.zeros(L, dtype=np.float32)
        qcols = col.get(q)
        if not qcols:
            out[q] = scores
            continue
        for i in range(L):
            c = Counter(qcols.get(i, {}))
            c[seq[i]] += 1  # include query
            total = sum(c.values())
            if total <= 1:
                continue
            H = 0.0
            for n in c.values():
                p = n / total
                H -= p * math.log(p)
            scores[i] = float(max(0.0, min(1.0, 1.0 - H / log_aa)))
        out[q] = scores
    n_cov = sum(1 for s in out.values() if float(s.max()) > 0)
    print(f"[homology] conservation from {n_rows} aligned hit rows: "
          f"{n_cov}/{len(sequences)} proteins have ≥1 conserved column "
          f"(min_pident={min_pident})")
    return out


def _knn_prior(
    query_ids: List[str],
    hits: Dict[str, List[Tuple[str, float, float]]],
    train_id_to_row: Dict[str, int],
    Y_train: sp.csr_matrix,
) -> sp.csr_matrix:
    """bitscore-weighted label transfer: S = (W @ Y) / row_sum(W)."""
    rows, cols, data = [], [], []
    for i, q in enumerate(query_ids):
        for t, _p, bits in hits.get(q, []):
            j = train_id_to_row.get(t)
            if j is None or bits <= 0:
                continue
            rows.append(i)
            cols.append(j)
            data.append(float(bits))
    if not data:
        return sp.csr_matrix((len(query_ids), Y_train.shape[1]), dtype=np.float32)
    W = sp.csr_matrix((data, (rows, cols)), shape=(len(query_ids), Y_train.shape[0]), dtype=np.float32)
    W.sum_duplicates()
    S = W @ Y_train
    norm = np.asarray(W.sum(1)).ravel()
    norm[norm == 0] = 1.0
    S = S.tocsr()
    # row-normalize without densifying
    S = sp.diags(1.0 / norm) @ S
    return S.astype(np.float32)


def build_homology(cfg: dict, bundle: DataBundle) -> HomologyBundle:
    """Run / load MMseqs2 homology + conservation for the given DataBundle."""
    data_cfg = cfg["data"]
    hcfg = cfg.get("homology", {})
    cache_dir = Path(data_cfg.get("cache_root") or data_cfg.get("v2_cache_dir")) / f"homology_{bundle.meta['cache_key']}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_pkl = cache_dir / "homology_bundle.pkl"
    if cache_pkl.exists() and not data_cfg.get("rebuild", False) and not hcfg.get("rebuild", False):
        log("homology", f"loading cached HomologyBundle {cache_pkl}")
        with open(cache_pkl, "rb") as f:
            hb = pickle.load(f)
        _print_homology(hb, bundle)
        return hb

    mmseqs = _mmseqs_bin(cfg)
    fa = fasta_dir(bundle, cfg)
    sens = float(hcfg.get("sensitivity", 7.5))
    evalue = float(hcfg.get("evalue", 0.001))
    max_hits = int(hcfg.get("max_hits", 50))
    threads = int(hcfg.get("threads", 16))

    # Combined query FASTA (val+test+train) against train DB for priors;
    # train self-search (exclude self) also feeds conservation.
    work = cache_dir / "mmseqs_work"
    work.mkdir(parents=True, exist_ok=True)

    train_fa = fa / "train.fasta"
    # All-vs-train for val/test; train-vs-train for train priors + conservation.
    search_jobs = {
        "train": (train_fa, train_fa, True),
        "val": (fa / "val.fasta", train_fa, False),
        "test": (fa / "test.fasta", train_fa, False),
    }
    all_hits: Dict[str, List[Tuple[str, float, float]]] = {}
    aln_tsvs = []
    for name, (qfa, tfa, excl) in search_jobs.items():
        tsv = cache_dir / f"hits_{name}.tsv"
        if not tsv.exists() or hcfg.get("rebuild", False) or data_cfg.get("rebuild", False):
            _easy_search(
                mmseqs, qfa, tfa, tsv, work,
                sensitivity=sens, evalue=evalue, max_hits=max_hits, threads=threads,
                with_aln=True,
            )
        else:
            print(f"[homology] reusing existing {tsv}")
        parsed = _parse_hits(tsv, exclude_self=excl)
        all_hits.update(parsed)
        aln_tsvs.append(tsv)

    # Best identity / bin for every protein we searched.
    best_pident: Dict[str, float] = {}
    best_hit: Dict[str, Optional[str]] = {}
    id_bin: Dict[str, str] = {}
    for split in (bundle.train, bundle.val, bundle.test):
        for pid in split.ids:
            hs = all_hits.get(pid, [])
            if not hs:
                best_pident[pid] = 0.0
                best_hit[pid] = None
                id_bin[pid] = "no_hit"
            else:
                # max by pident (not bits) for identity strata
                t, p, _b = max(hs, key=lambda x: x[1])
                best_pident[pid] = p
                best_hit[pid] = t
                id_bin[pid] = identity_bin(p)

    # Print identity-bin coverage (especially val/test vs train).
    for split in (bundle.val, bundle.test):
        counts = Counter(id_bin[pid] for pid in split.ids)
        n_hit = sum(1 for pid in split.ids if id_bin[pid] != "no_hit")
        print(f"[homology] {split.name} identity bins vs train: {dict(counts)} "
              f"| hit_rate={n_hit}/{len(split)} ({n_hit/max(len(split),1):.1%})")

    # kNN priors per namespace, stacked train/val/test in split order later via helper.
    train_id_to_row = {pid: i for i, pid in enumerate(bundle.train.ids)}
    priors: Dict[str, Dict[str, sp.csr_matrix]] = {}
    for ns in NS_LIST:
        Y = bundle.labels(bundle.train, ns)
        priors[ns] = {}
        for split in (bundle.train, bundle.val, bundle.test):
            P = _knn_prior(split.ids, all_hits, train_id_to_row, Y)
            nnz_rows = int((P.getnnz(axis=1) > 0).sum()) if P.nnz else 0
            print(f"[homology] kNN prior {split.name}/{ns}: shape={P.shape} "
                  f"nnz={P.nnz} rows_with_signal={nnz_rows}/{len(split)} "
                  f"({nnz_rows/max(len(split),1):.1%})")
            priors[ns][split.name] = P

    # Conservation: parse train+val+test alignment TSVs.
    seq_map = {}
    for split in (bundle.train, bundle.val, bundle.test):
        for pid, seq in zip(split.ids, split.sequences):
            seq_map[pid] = seq
    conservation: Dict[str, np.ndarray] = {}
    for tsv in aln_tsvs:
        # Only update proteins present in this TSV's queries.
        part = _parse_aln_conservation(tsv, seq_map, min_pident=float(hcfg.get("cons_min_pident", 30.0)))
        conservation.update(part)

    # Merge UniProt conserved_site weak seed: bump those positions to ≥0.5 if MSA was empty there.
    n_seed = 0
    for split in (bundle.train, bundle.val, bundle.test):
        if not split.sites:
            continue
        for pid, sites, seq in zip(split.ids, split.sites, split.sequences):
            spans = sites.get("conserved_site") or []
            if not spans:
                continue
            arr = conservation.get(pid)
            if arr is None:
                arr = np.zeros(len(seq), dtype=np.float32)
                conservation[pid] = arr
            for start, end in spans:
                lo = max(0, start - 1)
                hi = min(len(seq), end)
                if hi <= lo:
                    continue
                bump = arr[lo:hi] < 0.5
                if bump.any():
                    arr[lo:hi] = np.maximum(arr[lo:hi], 0.5)
                    n_seed += 1
    print(f"[homology] applied UniProt conserved_site weak seed on {n_seed} span bumps")

    # Flatten priors for pickle: store as priors[ns][split]
    hb = HomologyBundle(
        hits=all_hits,
        best_pident=best_pident,
        best_hit=best_hit,
        identity_bin=id_bin,
        priors=priors,  # type: ignore[arg-type]
        conservation=conservation,
        meta={
            "cache_key": bundle.meta["cache_key"],
            "sensitivity": sens,
            "evalue": evalue,
            "max_hits": max_hits,
            "ident_bins": IDENT_BINS,
            "n_queries_with_hits": sum(1 for v in all_hits.values() if v),
            "n_conservation": sum(1 for s in conservation.values() if float(s.max()) > 0),
        },
    )
    with open(cache_pkl, "wb") as f:
        pickle.dump(hb, f, protocol=pickle.HIGHEST_PROTOCOL)
    # Also dump a small JSON summary for humans.
    summary = {
        "cache_key": hb.meta["cache_key"],
        "n_hit_queries": hb.meta["n_queries_with_hits"],
        "n_conservation": hb.meta["n_conservation"],
        "val_bins": dict(Counter(id_bin[p] for p in bundle.val.ids)),
        "test_bins": dict(Counter(id_bin[p] for p in bundle.test.ids)),
    }
    (cache_dir / "homology_summary.json").write_text(json.dumps(summary, indent=2))
    log("homology", f"cached HomologyBundle -> {cache_pkl}")
    _print_homology(hb, bundle)
    return hb


def conservation_matrix(split: Split, hb: HomologyBundle) -> List[Optional[np.ndarray]]:
    return [hb.conservation.get(pid) for pid in split.ids]


def prior_matrix(split: Split, hb: HomologyBundle, ns: str) -> sp.csr_matrix:
    return hb.priors[ns][split.name]


def _print_homology(hb: HomologyBundle, bundle: DataBundle) -> None:
    for split in (bundle.val, bundle.test):
        bins = Counter(hb.identity_bin.get(pid, "no_hit") for pid in split.ids)
        print(f"[homology] {split.name} bins: {dict(bins)}")
    print(f"[homology] conservation vectors: {hb.meta.get('n_conservation')} proteins with signal")
