"""Multi-scale triangulation for goal.md empirical discipline.

Reports Fmax / IA-Fmax (and optional AUPR) on strata that match local↔global
pattern tracking in RESEARCHER_NOVELTY_TRIANGULATION.md:

  - identity bins (homology reliability)
  - term-frequency bands (common / mid / rare) via masked term subsets
  - A0A vs non-A0A (Swiss-Prot→TrEMBL proxy)

Not a claim generator — a measurement instrument. Always print mean-pool /
TRIV / knn / primary side by side at global level in evaluate.py; this module
adds stratified cuts.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))


def _fmax_ia_subset(
    logits: np.ndarray,
    Y: sp.csr_matrix,
    ia: np.ndarray,
    row_mask: np.ndarray,
    col_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """IA-Fmax and plain Fmax on a protein subset (and optional term subset)."""
    row_mask = np.asarray(row_mask, dtype=bool)
    if row_mask.sum() == 0:
        return {"n": 0, "fmax": float("nan"), "ia_fmax": float("nan")}
    L = logits[row_mask]
    Ys = Y[row_mask]
    if col_mask is not None:
        col_mask = np.asarray(col_mask, dtype=bool)
        if col_mask.sum() == 0:
            return {"n": int(row_mask.sum()), "fmax": float("nan"), "ia_fmax": float("nan")}
        L = L[:, col_mask]
        Ys = Ys[:, col_mask]
        ia_use = np.asarray(ia, dtype=np.float32)[col_mask]
    else:
        ia_use = np.asarray(ia, dtype=np.float32)

    Yd = Ys.toarray().astype(np.float32)
    P = _sigmoid(L)
    # plain Fmax (unweighted)
    best_f = 0.0
    for thr in np.linspace(0.01, 0.99, 40):
        pred = (P >= thr).astype(np.float32)
        tp = (pred * Yd).sum(1)
        pr = pred.sum(1)
        rc_den = Yd.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(pr > 0, tp / pr, 0.0)
            rec = np.where(rc_den > 0, tp / rc_den, 0.0)
        mask = rc_den > 0
        if not mask.any():
            continue
        p, r = float(prec[mask].mean()), float(rec[mask].mean())
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        best_f = max(best_f, f)

    # IA-Fmax
    best_ia = 0.0
    w_true = (Yd * ia_use[None]).sum(1)
    mask = w_true > 0
    if mask.any():
        for thr in np.linspace(0.01, 0.99, 40):
            pred = (P >= thr).astype(np.float32)
            tp = (pred * Yd * ia_use[None]).sum(1)
            pr = (pred * ia_use[None]).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                prec = np.where(pr > 0, tp / pr, 0.0)
                rec = np.where(w_true > 0, tp / w_true, 0.0)
            p, r = float(prec[mask].mean()), float(rec[mask].mean())
            f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
            best_ia = max(best_ia, f)

    return {"n": int(row_mask.sum()), "fmax": float(best_f), "ia_fmax": float(best_ia)}


def term_rarity_masks(Y_train: sp.csr_matrix) -> Dict[str, np.ndarray]:
    """common / mid / rare by train annotation count tertiles (goal.md imbalance)."""
    counts = np.asarray(Y_train.sum(axis=0)).ravel().astype(np.float64)
    # terms with 0 train count → rare
    qs = np.quantile(counts[counts > 0], [1 / 3, 2 / 3]) if (counts > 0).any() else (0.0, 0.0)
    lo, hi = float(qs[0]), float(qs[1])
    return {
        "rare": counts <= lo,
        "mid": (counts > lo) & (counts <= hi),
        "common": counts > hi,
        "_thresholds": np.array([lo, hi], dtype=np.float64),
    }


def a0a_mask(ids: Sequence[str]) -> np.ndarray:
    """TrEMBL-leaning proxy: UniProt accessions starting with A0A."""
    return np.array([str(pid).startswith("A0A") for pid in ids], dtype=bool)


def triangulate_arm(
    name: str,
    logits: np.ndarray,
    Y: sp.csr_matrix,
    ia: np.ndarray,
    *,
    identity_bins: List[str],
    ids: List[str],
    rarity: Dict[str, np.ndarray],
) -> dict:
    """Build stratified report for one prediction arm."""
    n = logits.shape[0]
    assert len(identity_bins) == n and len(ids) == n
    out: dict = {"arm": name, "global": _fmax_ia_subset(logits, Y, ia, np.ones(n, dtype=bool))}

    # Identity strata
    bins_arr = np.asarray(identity_bins)
    by_id = {}
    for b in sorted(set(bins_arr.tolist())):
        m = bins_arr == b
        by_id[b] = _fmax_ia_subset(logits, Y, ia, m)
    out["by_identity"] = by_id

    # Term rarity (all proteins, term subset)
    by_rare = {}
    for band in ("rare", "mid", "common"):
        by_rare[band] = _fmax_ia_subset(logits, Y, ia, np.ones(n, dtype=bool), rarity[band])
    out["by_term_rarity"] = by_rare
    out["rarity_thresholds"] = rarity["_thresholds"].tolist()

    # A0A shift proxy
    a0a = a0a_mask(ids)
    out["by_curation_proxy"] = {
        "A0A": _fmax_ia_subset(logits, Y, ia, a0a),
        "non_A0A": _fmax_ia_subset(logits, Y, ia, ~a0a),
    }
    return out


def pattern_flags(tri_primary: dict, tri_knn: dict, tri_hard: dict) -> dict:
    """Local↔global consistency checks for H2/H3 (researcher pattern matcher)."""
    flags = {}
    # H3: ge80 / 100 should not drop >0.01 IA vs knn
    for b in ("ge80", "80-95", "95-99.9", "100"):
        p = tri_primary.get("by_identity", {}).get(b, {})
        k = tri_knn.get("by_identity", {}).get(b, {})
        if p.get("n", 0) and k.get("ia_fmax") == k.get("ia_fmax"):  # not nan
            if k.get("ia_fmax") == k.get("ia_fmax") and p.get("ia_fmax") == p.get("ia_fmax"):
                if not (np.isnan(k["ia_fmax"]) or np.isnan(p["ia_fmax"])):
                    flags[f"H3_{b}_delta_vs_knn"] = float(p["ia_fmax"] - k["ia_fmax"])
                    flags[f"H3_{b}_ok"] = bool(p["ia_fmax"] >= k["ia_fmax"] - 0.01)
    # H2: InterLabel primary vs hard on mid bins
    for b in ("50-80", "50_80", "no_hit"):
        p = tri_primary.get("by_identity", {}).get(b, {})
        h = tri_hard.get("by_identity", {}).get(b, {})
        if p.get("n") and h.get("n") and not np.isnan(p.get("ia_fmax", np.nan)) and not np.isnan(h.get("ia_fmax", np.nan)):
            flags[f"H2_{b}_delta_vs_hard"] = float(p["ia_fmax"] - h["ia_fmax"])
    # H1 signal: rare term band
    pr = tri_primary.get("by_term_rarity", {}).get("rare", {})
    flags["H1_rare_ia"] = pr.get("ia_fmax")
    flags["H1_rare_n_terms_proxy"] = pr.get("n")
    # H5 A0A
    a0 = tri_primary.get("by_curation_proxy", {}).get("A0A", {})
    na = tri_primary.get("by_curation_proxy", {}).get("non_A0A", {})
    flags["H5_A0A_ia"] = a0.get("ia_fmax")
    flags["H5_nonA0A_ia"] = na.get("ia_fmax")
    if a0.get("n") and na.get("n") and not np.isnan(a0.get("ia_fmax", np.nan)) and not np.isnan(na.get("ia_fmax", np.nan)):
        flags["H5_A0A_minus_non"] = float(a0["ia_fmax"] - na["ia_fmax"])
    return flags


def print_tri_summary(ns: str, arm: str, block: dict) -> None:
    g = block.get("global", {})
    print(
        f"[triangulation] {ns}/{arm}: n={g.get('n')} F={g.get('fmax', float('nan')):.4f} "
        f"IA={g.get('ia_fmax', float('nan')):.4f}",
        flush=True,
    )
    for b, row in sorted(block.get("by_identity", {}).items()):
        if row.get("n", 0) == 0:
            continue
        print(
            f"[triangulation]   id={b:<10} n={row['n']:>5} "
            f"F={row['fmax']:.4f} IA={row['ia_fmax']:.4f}",
            flush=True,
        )
    for band in ("rare", "mid", "common"):
        row = block.get("by_term_rarity", {}).get(band, {})
        if row.get("n", 0) == 0:
            continue
        print(
            f"[triangulation]   term={band:<7} F={row.get('fmax', float('nan')):.4f} "
            f"IA={row.get('ia_fmax', float('nan')):.4f}",
            flush=True,
        )
    for cur, row in block.get("by_curation_proxy", {}).items():
        if row.get("n", 0) == 0:
            continue
        print(
            f"[triangulation]   curation={cur:<8} n={row['n']:>5} "
            f"F={row['fmax']:.4f} IA={row['ia_fmax']:.4f}",
            flush=True,
        )
