"""In-memory cafaeval-style IA-weighted Fmax (prop=max, norm=cafa).

Faithful to PFA knn_sharp.Scorer contract used for HiGO-R2 bars:
  - thresholds 0.01..0.99 step 0.01
  - scores cut at 0.01, top-1500 per protein, round to 3 decimals
  - max-propagate within namespace over parent edges
  - precision averaged over proteins with ≥1 positive-IA prediction
  - recall averaged over all proteins with GT in the namespace
  - IA-weighted Fmax; report per-namespace then mean (never max-across-NS)

Bars (PFA HiGO-R2_model.md §0, GO-GPT temporal test 8630):
  knn alone 0.7206 | HiGO-R2 0.7178 | GO-GPT beam 0.6866
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp


TAU = np.arange(0.01, 1.0, 0.01)
TOP_K = 1500
MIN_SCORE = 0.01


def max_propagate(P: np.ndarray, child_to_parents: List[List[int]]) -> np.ndarray:
    """cafaeval prop=max: push each child's score up to all ancestors (parent ≥ child)."""
    out = np.array(P, dtype=np.float64, copy=True)
    # GO depth is small; repeat leaf→root sweeps
    for _ in range(64):
        before = out.copy()
        for c, parents in enumerate(child_to_parents):
            if not parents:
                continue
            v = out[:, c]
            for p in parents:
                np.maximum(out[:, p], v, out=out[:, p])
        if np.allclose(before, out):
            break
    return out


def build_parent_index(vocab: List[str], parents: Dict[str, List[str]]) -> List[List[int]]:
    idx = {t: i for i, t in enumerate(vocab)}
    out: List[List[int]] = []
    for t in vocab:
        ps = []
        for p in parents.get(t, []):
            j = idx.get(p)
            if j is not None:
                ps.append(j)
        out.append(ps)
    return out


def densify_clip(P: np.ndarray, *, top_k: Optional[int] = None) -> np.ndarray:
    """cafaeval long-format discipline: floor, optional top-k, round.

    PFA applies top-1500 on the *joint* multi-namespace score matrix (~7.9k cols).
    When scoring a single namespace already (MFO/BPO/CCO separately), top-k must
    NOT re-apply — it destroyed MFO (IA 0.71 → 0.29 in diagnosis).
    """
    P = np.asarray(P, dtype=np.float64)
    P = np.where(P >= MIN_SCORE, P, 0.0)
    n, t = P.shape
    if top_k is None or t <= top_k:
        return np.round(P, 3)
    out = np.zeros_like(P)
    for i in range(n):
        row = P[i]
        if row.max() <= 0:
            continue
        keep = np.argpartition(row, -top_k)[-top_k:]
        out[i, keep] = np.round(row[keep], 3)
    return out


def ia_fmax_cafa(
    scores: np.ndarray,
    Y: sp.csr_matrix,
    ia: np.ndarray,
    *,
    child_to_parents: Optional[List[List[int]]] = None,
    propagate: bool = True,
    top_k: Optional[int] = None,
) -> dict:
    """Return best IA-weighted Fmax and the threshold that achieved it."""
    Yd = Y.toarray().astype(np.float64)
    P = np.asarray(scores, dtype=np.float64)
    if P.shape != Yd.shape:
        raise ValueError(f"score/Y shape mismatch {P.shape} vs {Yd.shape}")
    ia = np.asarray(ia, dtype=np.float64)
    if float(ia.max()) <= 0:
        ia = np.ones(P.shape[1], dtype=np.float64)

    if propagate and child_to_parents is not None:
        P = max_propagate(P, child_to_parents)
    # Default: no top-k for per-namespace matrices (see densify_clip docstring)
    P = densify_clip(P, top_k=top_k)

    w_true = (Yd * ia[None]).sum(1)
    gt_mask = w_true > 0
    if not gt_mask.any():
        return {"ia_fmax": 0.0, "threshold": 0.0, "precision": 0.0, "recall": 0.0}

    best_f, best_t, best_p, best_r = 0.0, 0.0, 0.0, 0.0
    for thr in TAU:
        pred = (P >= thr).astype(np.float64)
        tp = (pred * Yd * ia[None]).sum(1)
        pr_mass = (pred * ia[None]).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec_i = np.where(pr_mass > 0, tp / pr_mass, 0.0)
            rec_i = np.where(w_true > 0, tp / w_true, 0.0)
        # CAFA: evaluate only proteins with GT in this namespace.
        # Precision: among GT proteins that have ≥1 positive-IA prediction.
        # (Including no-GT proteins with homolog MF transfer was tanking P —
        #  diagnosis: MFO 0.71 → 0.29 from that alone.)
        pred_and_gt = (pr_mass > 0) & gt_mask
        if pred_and_gt.any():
            p = float(prec_i[pred_and_gt].mean())
        else:
            p = 0.0
        r = float(rec_i[gt_mask].mean())
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        if f > best_f:
            best_f, best_t, best_p, best_r = f, float(thr), p, r
    return {
        "ia_fmax": float(best_f),
        "threshold": best_t,
        "precision": best_p,
        "recall": best_r,
    }


def score_prior_bundle(
    priors: Dict[str, sp.csr_matrix],
    labels: Dict[str, sp.csr_matrix],
    ia_per_ns: Dict[str, np.ndarray],
    vocab: Dict[str, List[str]],
    parents: Dict[str, List[str]],
    namespaces: Tuple[str, ...] = ("MFO", "BPO", "CCO"),
) -> dict:
    """Score knn priors per namespace with cafaeval-style IA-Fmax; mean of three."""
    per = {}
    vals = []
    for ns in namespaces:
        if ns not in priors or ns not in labels or not vocab.get(ns):
            continue
        P = priors[ns].toarray()
        Y = labels[ns]
        ia = ia_per_ns[ns]
        c2p = build_parent_index(vocab[ns], parents)
        row = ia_fmax_cafa(P, Y, ia, child_to_parents=c2p, propagate=True)
        per[ns] = row
        vals.append(row["ia_fmax"])
        print(f"[cafaeval_scorer] {ns}: IA-Fmax={row['ia_fmax']:.4f} "
              f"thr={row['threshold']:.2f} P={row['precision']:.4f} R={row['recall']:.4f}",
              flush=True)
    mean = float(np.mean(vals)) if vals else 0.0
    print(f"[cafaeval_scorer] IA-Fw_mean={mean:.4f} | HiGO-R2 knn bar=0.7206 HiGO-R2=0.7178",
          flush=True)
    return {"per_ns": per, "ia_fw_mean": mean, "n_ns": len(vals)}
