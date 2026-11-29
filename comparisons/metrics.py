"""Multi-metric helpers for the comparisons board (kept out of the model package)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import scipy.sparse as sp


def sigmoid_from_logits(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))


def fmax(P: np.ndarray, Y) -> float:
    Yd = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    Yd = Yd.astype(np.float64)
    P = np.asarray(P, dtype=np.float64)
    best = 0.0
    for thr in np.linspace(0.01, 0.99, 50):
        pred = (P >= thr).astype(np.float64)
        tp = (pred * Yd).sum(1)
        pr = pred.sum(1)
        rc = Yd.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(pr > 0, tp / pr, 0.0)
            rec = np.where(rc > 0, tp / rc, 0.0)
        mask = rc > 0
        if not mask.any():
            continue
        p, r = float(prec[mask].mean()), float(rec[mask].mean())
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        best = max(best, f)
    return best


def ia_fmax_fast(P: np.ndarray, Y, ia: np.ndarray, *, n_thr: int = 40) -> float:
    Yd = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    Yd = Yd.astype(np.float64)
    P = np.asarray(P, dtype=np.float64)
    ia = np.asarray(ia, dtype=np.float64)
    w_true = (Yd * ia[None]).sum(1)
    mask = w_true > 0
    if not mask.any():
        return 0.0
    best = 0.0
    for thr in np.linspace(0.01, 0.99, n_thr):
        pred = (P >= thr).astype(np.float64)
        tp = (pred * Yd * ia[None]).sum(1)
        pr = (pred * ia[None]).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(pr > 0, tp / pr, 0.0)
            rec = np.where(w_true > 0, tp / w_true, 0.0)
        p, r = float(prec[mask].mean()), float(rec[mask].mean())
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        best = max(best, f)
    return best


def smin(P: np.ndarray, Y, ia: np.ndarray) -> float:
    Yd = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    Yd = Yd.astype(np.float32)
    P = np.asarray(P, dtype=np.float32)
    ia = np.asarray(ia, dtype=np.float32)
    best = float("inf")
    for thr in np.linspace(0.01, 0.99, 50):
        pred = (P >= thr).astype(np.float32)
        ru = ((Yd * (1 - pred)) * ia[None]).sum(1)
        mi = (((1 - Yd) * pred) * ia[None]).sum(1)
        s = float(np.mean(np.sqrt(ru ** 2 + mi ** 2)))
        best = min(best, s)
    return 0.0 if best == float("inf") else best


def aupr_auc_mcc(P: np.ndarray, Y, *, max_terms: int = 4000) -> Dict[str, float]:
    """Macro AUPR/AUC over a subsample of terms with positives (speed cap)."""
    from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

    Yd = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    Yd = Yd.astype(np.float32)
    P = np.asarray(P, dtype=np.float32)
    pos = np.where(Yd.sum(0) >= 1)[0]
    if len(pos) > max_terms:
        rng = np.random.default_rng(42)
        pos = rng.choice(pos, size=max_terms, replace=False)
    auprs, aucs = [], []
    for j in pos:
        y = Yd[:, j]
        if y.sum() < 1 or y.sum() == len(y):
            continue
        try:
            auprs.append(average_precision_score(y, P[:, j]))
            aucs.append(roc_auc_score(y, P[:, j]))
        except ValueError:
            continue
    pred = (P >= 0.5).ravel()
    mcc = float(matthews_corrcoef(Yd.ravel(), pred)) if Yd.size else 0.0
    return {
        "aupr": float(np.mean(auprs)) if auprs else 0.0,
        "auc": float(np.mean(aucs)) if aucs else 0.0,
        "mcc": mcc,
        "n_terms_scored": int(len(auprs)),
    }


def full_suite(P: np.ndarray, Y, ia: np.ndarray) -> Dict[str, float]:
    row = {
        "fmax": fmax(P, Y),
        "ia_fmax": ia_fmax_fast(P, Y, ia),
        "smin": smin(P, Y, ia),
    }
    row.update(aupr_auc_mcc(P, Y))
    return row
