"""HiGO-R2 identity-sharpened kNN prior (T5_k50_g0_na).

Ported from PFA `cafa6/knn_sharp.py` KNN.prior — the component that alone
scores ~0.7206 IA-w Fmax on the GO-GPT temporal test. Do not replace with
plain bitscore averaging.

    w_j = bits_j * exp((pident_j - max_pident) / T) * qcov^gamma
    p_t = min(1, sum_j w_j y_jt / den)
    norm="aspect": den = weight of hits that have any label in that aspect

DIAMOND search is preferred (--more-sensitive); MMseqs2 is a fallback only.
"""
from __future__ import annotations

import json
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from pipeline.config import log
from pipeline.data_loading import DataBundle, Split, fasta_dir

# Pre-registered HiGO-R2 setting
DEFAULT_T = 5.0
DEFAULT_K = 50
DEFAULT_GAMMA = 0.0
DEFAULT_NORM = "aspect"

# GO aspect roots (MF, BP, CC) — same as cafaeval / HiGO-R2
ROOT_TERMS = ("GO:0003674", "GO:0008150", "GO:0005575")
NS_TO_ROOT = {"MFO": "GO:0003674", "BPO": "GO:0008150", "CCO": "GO:0005575"}


def _diamond_bin(cfg: dict) -> Optional[str]:
    path = cfg.get("homology", {}).get("diamond_bin") or shutil.which("diamond")
    if path and Path(path).exists():
        return str(path)
    # Known install locations
    for cand in (
        "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/diamond/diamond",
        "/home/aj0486@students.ad.unt.edu/PFA/cafa6/tools/diamond/diamond",
    ):
        if Path(cand).exists():
            return cand
    return None


def _mmseqs_bin(cfg: dict) -> Optional[str]:
    path = cfg.get("homology", {}).get("mmseqs_bin") or shutil.which("mmseqs")
    return str(path) if path and Path(path).exists() else None


def _write_fasta(ids: List[str], seqs: List[str], path: Path) -> None:
    with open(path, "w") as f:
        for pid, seq in zip(ids, seqs):
            f.write(f">{pid}\n{seq}\n")


def diamond_search(
    diamond: str,
    query_fa: Path,
    target_fa: Path,
    out_tsv: Path,
    *,
    max_hits: int = 50,
    evalue: float = 1e-3,
    threads: int = 32,
) -> Path:
    """DIAMOND blastp --more-sensitive (HiGO-R2 search)."""
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(out_tsv.parent)) as tmp:
        tmp = Path(tmp)
        db = tmp / "db"
        subprocess.run(
            [diamond, "makedb", "--in", str(target_fa), "-d", str(db), "--quiet"],
            check=True,
        )
        subprocess.run(
            [
                diamond, "blastp",
                "-d", str(db), "-q", str(query_fa), "-o", str(out_tsv),
                "--more-sensitive", "-e", str(evalue), "-k", str(max_hits),
                "-p", str(threads), "--quiet",
                "--outfmt", "6", "qseqid", "sseqid", "pident", "bitscore", "evalue", "qcovhsp",
            ],
            check=True,
        )
    n = sum(1 for _ in open(out_tsv))
    print(f"[knn_sharp] DIAMOND wrote {out_tsv} ({n} hit rows, --more-sensitive -k {max_hits})")
    return out_tsv


def mmseqs_search_fallback(
    mmseqs: str,
    query_fa: Path,
    target_fa: Path,
    out_tsv: Path,
    *,
    max_hits: int = 50,
    evalue: float = 1e-3,
    threads: int = 32,
    sensitivity: float = 7.5,
) -> Path:
    """Fallback when DIAMOND is missing — same columns, weaker than R2."""
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(out_tsv.parent)) as tmp:
        tmp = Path(tmp)
        subprocess.run(
            [
                mmseqs, "easy-search", str(query_fa), str(target_fa), str(out_tsv), str(tmp),
                "-s", str(sensitivity), "-e", str(evalue), "--max-seqs", str(max_hits),
                "--threads", str(threads),
                "--format-output", "query,target,pident,bits,evalue,qcov",
                "-v", "1",
            ],
            check=True,
        )
    print(f"[knn_sharp] WARNING: MMseqs2 fallback (not HiGO-R2 DIAMOND) -> {out_tsv}")
    return out_tsv


def _parse_hits(
    tsv: Path, exclude_self: bool = True,
) -> Dict[str, List[Tuple[str, float, float, float]]]:
    """q -> [(s, pident, bits, qcov), ...] sorted by bits desc."""
    hits: Dict[str, List[Tuple[str, float, float, float]]] = {}
    n_self = 0
    with open(tsv) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            q, s, pident, bits = parts[0], parts[1], float(parts[2]), float(parts[3])
            qcov = float(parts[5]) if len(parts) > 5 else 100.0
            if exclude_self and q == s:
                n_self += 1
                continue
            hits.setdefault(q, []).append((s, pident, bits, qcov))
    for q in hits:
        hits[q].sort(key=lambda x: -x[2])
    print(f"[knn_sharp] parsed hits for {len(hits)} queries (excluded {n_self} self-hits)")
    return hits


def sharpened_prior(
    query_ids: List[str],
    hits: Dict[str, List[Tuple[str, float, float, float]]],
    db_id_to_row: Dict[str, int],
    Y_db: sp.csr_matrix,
    term_ns: np.ndarray,
    root_cols: List[int],
    *,
    T: float = DEFAULT_T,
    k: int = DEFAULT_K,
    gamma: float = DEFAULT_GAMMA,
    norm: str = DEFAULT_NORM,
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Return (P [Nq×T], max_pident [Nq], has_hit [Nq]).

    Matches PFA knn_sharp.KNN.prior for T5_k50_g0_na.
    """
    n_q = len(query_ids)
    n_db = Y_db.shape[0]
    rows, cols, data = [], [], []
    max_pid = np.zeros(n_q, np.float32)
    has_hit = np.zeros(n_q, dtype=bool)

    for i, q in enumerate(query_ids):
        hs = hits.get(q, [])[:k]
        if not hs:
            continue
        has_hit[i] = True
        mx = max(p for _, p, _, _ in hs)
        max_pid[i] = mx
        for s, pident, bits, qcov in hs:
            j = db_id_to_row.get(s)
            if j is None or bits <= 0:
                continue
            w = bits * (np.exp((pident - mx) / T) if np.isfinite(T) else 1.0)
            if gamma:
                w *= max(qcov / 100.0, 1e-3) ** gamma
            rows.append(i)
            cols.append(j)
            data.append(float(w))

    if not data:
        print("[knn_sharp] WARNING: no usable hit weights — returning zeros")
        return (
            sp.csr_matrix((n_q, Y_db.shape[1]), dtype=np.float32),
            max_pid,
            has_hit,
        )

    W = sp.csr_matrix((data, (rows, cols)), shape=(n_q, n_db), dtype=np.float32)
    W.sum_duplicates()
    P = (W @ Y_db).tocsr()
    # Row-wise normalisation
    prow = np.repeat(np.arange(P.shape[0]), np.diff(P.indptr))
    if norm == "aspect" and root_cols and len(term_ns) == Y_db.shape[1]:
        # Weight mass per aspect from hits that carry that aspect's root
        D = (W @ Y_db[:, root_cols]).toarray()  # Nq × 3
        # Map each term column to aspect index via term_ns
        den = np.zeros(P.data.shape[0], dtype=np.float64)
        for idx in range(P.data.shape[0]):
            r = prow[idx]
            t = P.indices[idx]
            a = int(term_ns[t])
            if 0 <= a < D.shape[1]:
                den[idx] = D[r, a]
            else:
                den[idx] = 1e-12
        P.data = np.minimum(P.data / np.maximum(den, 1e-12), 1.0).astype(np.float32)
    else:
        den = np.asarray(W.sum(1)).ravel()
        den[den == 0] = 1.0
        P = sp.diags(1.0 / den) @ P
        P = P.tocsr()
        P.data = np.minimum(P.data, 1.0).astype(np.float32)

    nnz_rows = int((P.getnnz(axis=1) > 0).sum()) if P.nnz else 0
    print(f"[knn_sharp] prior shape={P.shape} nnz={P.nnz} "
          f"rows_with_signal={nnz_rows}/{n_q} ({nnz_rows/max(n_q,1):.1%}) "
          f"T={T} k={k} gamma={gamma} norm={norm}")
    return P, max_pid, has_hit


def _term_ns_and_roots(bundle: DataBundle, ns: str) -> Tuple[np.ndarray, List[int]]:
    """term_ns[j] = aspect index; root_cols = [MF,BP,CC] column indices in this vocab.

    For single-namespace Y matrices we use aspect index 0 and root_cols=[root_idx].
    """
    vocab = bundle.vocab[ns]
    root = NS_TO_ROOT[ns]
    term_ns = np.zeros(len(vocab), dtype=np.int8)  # all same aspect
    root_cols = []
    if root in {t: i for i, t in enumerate(vocab)}:
        root_cols = [{t: i for i, t in enumerate(vocab)}[root]]
    return term_ns, root_cols


def build_sharpened_homology(cfg: dict, bundle: DataBundle) -> dict:
    """DIAMOND (or MMseqs fallback) search + T5_k50_g0_na priors for train/val/test.

    Reference DB = train ∪ val (HiGO-R2 train+val references). Labels from each
    split's GO terms already true-path closed in DataBundle.
    """
    data_cfg = cfg["data"]
    hcfg = cfg.get("homology", {})
    cache_root = Path(data_cfg.get("cache_root") or data_cfg.get("v2_cache_dir"))
    # bump: exclude_self on val (train∪val DB) — invalidates poisoned ~0.98 val caches
    cache_dir = cache_root / f"knn_sharp_{bundle.meta['cache_key']}_esv2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_pkl = cache_dir / "knn_sharp_bundle.pkl"
    if cache_pkl.exists() and not data_cfg.get("rebuild") and not hcfg.get("rebuild"):
        log("knn_sharp", f"loading cached {cache_pkl}")
        with open(cache_pkl, "rb") as f:
            cached = pickle.load(f)
        if cached.get("meta", {}).get("exclude_self_val") is True:
            return cached
        print("[knn_sharp] cached bundle missing exclude_self_val — rebuilding")
        cache_pkl.unlink(missing_ok=True)

    T = float(hcfg.get("sharp_T", DEFAULT_T))
    k = int(hcfg.get("max_hits", DEFAULT_K))
    gamma = float(hcfg.get("sharp_gamma", DEFAULT_GAMMA))
    norm = str(hcfg.get("sharp_norm", DEFAULT_NORM))
    threads = int(hcfg.get("threads", 32))
    evalue = float(hcfg.get("evalue", 1e-3))

    # Reference DB = train ∪ val
    db_ids = list(bundle.train.ids) + list(bundle.val.ids)
    db_seqs = list(bundle.train.sequences) + list(bundle.val.sequences)
    db_terms = list(bundle.train.terms) + list(bundle.val.terms)
    db_id_to_row = {pid: i for i, pid in enumerate(db_ids)}
    print(f"[knn_sharp] reference DB = train∪val n={len(db_ids)} "
          f"(HiGO-R2 style; train-only is weaker)")

    fa = fasta_dir(bundle, cfg)
    db_fa = cache_dir / "db_trainval.fasta"
    _write_fasta(db_ids, db_seqs, db_fa)

    diamond = _diamond_bin(cfg)
    mmseqs = _mmseqs_bin(cfg)
    if not diamond and not mmseqs:
        raise FileNotFoundError("Need DIAMOND (preferred) or MMseqs2 for knn_sharp")

    # exclude_self must be True for any split whose IDs appear in the DB.
    # train∪val DB ⇒ train and val both self-hit unless excluded (val was
    # previously False → bogus ~0.98 IA-Fw from identity-100 self matches).
    search_jobs = {
        "train": (fa / "train.fasta", True),
        "val": (fa / "val.fasta", True),
        "test": (fa / "test.fasta", False),  # test ∉ DB
    }
    all_hits: Dict[str, List[Tuple[str, float, float, float]]] = {}
    for name, (qfa, excl) in search_jobs.items():
        tsv = cache_dir / f"hits_{name}.tsv"
        # Never reuse a zero-byte/partial TSV (DIAMOND truncates on start; a crash
        # would otherwise poison the next run with an "exists" empty file).
        reusable = (
            tsv.exists()
            and tsv.stat().st_size > 0
            and not hcfg.get("rebuild")
            and not data_cfg.get("rebuild")
        )
        if reusable:
            print(f"[knn_sharp] reusing {tsv} ({tsv.stat().st_size} bytes)")
        else:
            if tsv.exists() and tsv.stat().st_size == 0:
                print(f"[knn_sharp] discarding empty partial {tsv}")
                tsv.unlink()
            tmp_tsv = cache_dir / f"hits_{name}.tsv.partial"
            if tmp_tsv.exists():
                tmp_tsv.unlink()
            if diamond:
                diamond_search(diamond, qfa, db_fa, tmp_tsv, max_hits=k, evalue=evalue, threads=threads)
            else:
                mmseqs_search_fallback(
                    mmseqs, qfa, db_fa, tmp_tsv, max_hits=k, evalue=evalue, threads=threads,
                    sensitivity=float(hcfg.get("sensitivity", 7.5)),
                )
            if not tmp_tsv.exists() or tmp_tsv.stat().st_size == 0:
                raise RuntimeError(f"knn_sharp search produced empty output for {name}")
            tmp_tsv.replace(tsv)
        parsed = _parse_hits(tsv, exclude_self=excl)
        # For train queries, also drop hits that are the query itself already handled;
        # when excl=True self hits gone. Train∪val DB means a train query can hit its
        # own val-neighbor — fine.
        all_hits.update(parsed)

    priors: Dict[str, Dict[str, sp.csr_matrix]] = {}
    max_pident: Dict[str, float] = {}
    has_hit: Dict[str, bool] = {}
    best_hit: Dict[str, Optional[str]] = {}

    for ns in ("MFO", "BPO", "CCO"):
        # Build Y_db over train∪val for this namespace vocab
        index = {t: j for j, t in enumerate(bundle.vocab[ns])}
        r, c = [], []
        for i, terms in enumerate(db_terms):
            for t in terms:
                j = index.get(t)
                if j is not None:
                    r.append(i)
                    c.append(j)
        Y_db = sp.csr_matrix(
            (np.ones(len(r), np.float32), (r, c)),
            shape=(len(db_ids), len(bundle.vocab[ns])),
        )
        term_ns, root_cols = _term_ns_and_roots(bundle, ns)
        priors[ns] = {}
        for split in (bundle.train, bundle.val, bundle.test):
            P, mx, hh = sharpened_prior(
                split.ids, all_hits, db_id_to_row, Y_db, term_ns, root_cols,
                T=T, k=k, gamma=gamma, norm=norm,
            )
            priors[ns][split.name] = P
            for i, pid in enumerate(split.ids):
                max_pident[pid] = float(mx[i])
                has_hit[pid] = bool(hh[i])
                hs = all_hits.get(pid, [])
                best_hit[pid] = hs[0][0] if hs else None

    # Identity bins (7-bin, same as PFA)
    def _bin(p: float) -> str:
        if p <= 0:
            return "no_hit"
        if p < 30:
            return "<30"
        if p < 50:
            return "30-50"
        if p < 80:
            return "50-80"
        if p < 95:
            return "80-95"
        if p < 100:
            return "95-99.9"
        return "100"

    identity_bin = {pid: _bin(max_pident.get(pid, 0.0)) for pid in max_pident}
    for split in (bundle.val, bundle.test):
        from collections import Counter
        counts = Counter(identity_bin.get(pid, "no_hit") for pid in split.ids)
        n_hit = sum(1 for pid in split.ids if has_hit.get(pid))
        print(f"[knn_sharp] {split.name} bins: {dict(counts)} | "
              f"hit_rate={n_hit}/{len(split)} ({n_hit/max(len(split),1):.1%})")

    bundle_out = {
        "priors": priors,
        "max_pident": max_pident,
        "has_hit": has_hit,
        "best_hit": best_hit,
        "identity_bin": identity_bin,
        "hits": all_hits,
        "meta": {
            "cache_key": bundle.meta["cache_key"],
            "T": T, "k": k, "gamma": gamma, "norm": norm,
            "tool": "diamond" if diamond else "mmseqs_fallback",
            "setting": "T5_k50_g0_na",
            "db": "train+val",
            "n_db": len(db_ids),
            "exclude_self_val": True,
        },
    }
    with open(cache_pkl, "wb") as f:
        pickle.dump(bundle_out, f, protocol=pickle.HIGHEST_PROTOCOL)
    (cache_dir / "knn_sharp_summary.json").write_text(json.dumps(bundle_out["meta"], indent=2))
    log("knn_sharp", f"cached -> {cache_pkl}")
    return bundle_out


def prior_matrix(split: Split, knn_bundle: dict, ns: str) -> sp.csr_matrix:
    return knn_bundle["priors"][ns][split.name]


def as_homology_bundle(knn: dict, conservation: Optional[Dict[str, np.ndarray]] = None):
    """Adapt knn_sharp dict → HomologyBundle so train/eval keep one prior interface.

    Conservation is optional (HPSA metric path does not consume it). Prefer DIAMOND
    sharpened priors; do not fall back to plain bitscore averaging here.
    """
    from pipeline.retrieval_baselines import HomologyBundle

    # Drop qcov for HomologyBundle.hits shape (t, pident, bits)
    hits_3: Dict[str, List[Tuple[str, float, float]]] = {
        q: [(s, p, b) for s, p, b, *_ in hs] for q, hs in knn["hits"].items()
    }
    meta = dict(knn.get("meta") or {})
    meta["source"] = "knn_sharp"
    meta["n_queries_with_hits"] = int(sum(1 for v in knn["has_hit"].values() if v))
    meta["n_conservation"] = (
        sum(1 for s in (conservation or {}).values() if s is not None and float(np.max(s)) > 0)
        if conservation
        else 0
    )
    return HomologyBundle(
        hits=hits_3,
        best_pident=dict(knn["max_pident"]),
        best_hit=dict(knn["best_hit"]),
        identity_bin=dict(knn["identity_bin"]),
        priors=knn["priors"],
        conservation=dict(conservation or {}),
        meta=meta,
    )
