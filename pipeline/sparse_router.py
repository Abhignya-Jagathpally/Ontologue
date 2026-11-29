"""Homology-gated evidence router (dense HiGO vs sparse PLM+RAG).

Named design (plan Phase 2):
  dense (ge80 / high ID) → emit knn_sharp scores (HiGO-R2 floor)
  mid-ID               → InterLabelGO+ fuse(knn, neural)
  blind (no_hit/<30)   → neural + RAG refine (homology empty / weak)

Kill criterion: ge80 IA must not drop > ε vs knn alone.
Pre-registered blind target: +0.05 mean IA-Fw on no_hit∪<30 vs knn.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from pipeline.blend import (
    BLIND_BINS,
    INTERLABEL_ALPHA,
    INTERLABEL_HI_ID_FLOOR,
    INTERLABEL_HI_ID_THR,
    INTERLABEL_K,
    interlabelgo_dynamic_blend,
)

# Dense bins where HiGO-R2 knn_sharp must stay dominant
DENSE_BINS = {"100", "95-99.9", "80-95", "ge80"}
MID_BINS = {"50-80", "50_80", "30-50", "30_50"}

# Pre-registered success δ (blind IA-Fw mean vs knn on same proteins)
BLIND_IA_DELTA_PREREG = 0.05
# Max allowed ge80 regression vs knn (absolute IA-Fw)
GE80_REGRESSION_EPS = 0.005


def is_blind_bin(bin_label: str) -> bool:
    return bin_label in BLIND_BINS


def is_dense_bin(bin_label: str) -> bool:
    return bin_label in DENSE_BINS


def route_mask(identity_bins: Sequence[str]) -> Dict[str, np.ndarray]:
    """Boolean masks for router strata."""
    bins = np.asarray(identity_bins)
    return {
        "blind": np.isin(bins, list(BLIND_BINS)),
        "dense": np.isin(bins, list(DENSE_BINS)),
        "mid": np.isin(bins, list(MID_BINS)),
        "bins": bins,
    }


def homology_gated_route(
    S_knn: np.ndarray,
    S_neural: np.ndarray,
    identity_bins: Sequence[str],
    *,
    S_rag: Optional[np.ndarray] = None,
    max_pidents: Optional[np.ndarray] = None,
    alpha: float = INTERLABEL_ALPHA,
    k: float = INTERLABEL_K,
    hi_id_thr: float = INTERLABEL_HI_ID_THR,
    hi_id_floor=INTERLABEL_HI_ID_FLOOR,
    blind_rag_mix: float = 0.35,
) -> np.ndarray:
    """Emit final score matrix under homology-gated routing.

    - dense: S_knn
    - mid: InterLabelGO+(S_knn, S_neural)
    - blind: (1-λ)·S_neural + λ·S_rag  (S_rag defaults to S_neural if None)
    Unknown bins fall through to InterLabelGO+ when max_pidents given, else neural.
    """
    S_knn = np.asarray(S_knn, dtype=np.float32)
    S_neural = np.asarray(S_neural, dtype=np.float32)
    if S_knn.shape != S_neural.shape:
        raise ValueError(f"shape mismatch knn={S_knn.shape} neural={S_neural.shape}")
    masks = route_mask(identity_bins)
    out = np.array(S_neural, dtype=np.float32, copy=True)

    # Mid / unknown: InterLabelGO+ if identities available
    if max_pidents is not None:
        fused = interlabelgo_dynamic_blend(
            S_knn, S_neural, max_pidents,
            alpha=alpha, k=k, hi_id_thr=hi_id_thr, hi_id_floor=hi_id_floor,
        ).astype(np.float32)
        mid_or_unk = ~(masks["blind"] | masks["dense"])
        out[mid_or_unk] = fused[mid_or_unk]
    else:
        mid = masks["mid"]
        if mid.any():
            out[mid] = 0.5 * S_knn[mid] + 0.5 * S_neural[mid]

    # Dense: keep HiGO knn
    if masks["dense"].any():
        out[masks["dense"]] = S_knn[masks["dense"]]

    # Blind: neural ± RAG refine
    blind = masks["blind"]
    if blind.any():
        base = S_neural[blind]
        if S_rag is not None:
            rag = np.asarray(S_rag, dtype=np.float32)
            if rag.shape != S_knn.shape:
                raise ValueError(f"S_rag shape {rag.shape} != {S_knn.shape}")
            lam = float(np.clip(blind_rag_mix, 0.0, 1.0))
            out[blind] = (1.0 - lam) * base + lam * rag[blind]
        else:
            out[blind] = base

    n = len(identity_bins)
    print(
        f"[sparse_router] homology_gated: n={n} "
        f"dense={int(masks['dense'].sum())} mid={int(masks['mid'].sum())} "
        f"blind={int(masks['blind'].sum())} rag={'yes' if S_rag is not None else 'no'} "
        f"blind_rag_mix={blind_rag_mix} "
        f"prereg_blind_δ={BLIND_IA_DELTA_PREREG} ge80_eps={GE80_REGRESSION_EPS}",
        flush=True,
    )
    return out


def kill_criteria_report(
    *,
    ia_dense_knn: float,
    ia_dense_routed: float,
    ia_blind_knn: float,
    ia_blind_routed: float,
) -> dict:
    """Evaluate pre-registered kill / success criteria."""
    ge80_drop = float(ia_dense_knn - ia_dense_routed)
    blind_delta = float(ia_blind_routed - ia_blind_knn)
    ok_ge80 = ge80_drop <= GE80_REGRESSION_EPS
    ok_blind = blind_delta >= BLIND_IA_DELTA_PREREG
    return {
        "ge80_drop": ge80_drop,
        "ge80_ok": ok_ge80,
        "blind_delta": blind_delta,
        "blind_ok": ok_blind,
        "prereg_blind_delta": BLIND_IA_DELTA_PREREG,
        "ge80_eps": GE80_REGRESSION_EPS,
        "pass_both": bool(ok_ge80 and ok_blind),
    }
