"""Score-level fusion of a retrieval arm and a learned (neural) arm.

Flat function module (no classes), print-banner style -- see
pipeline/config.py and pipeline/evaluate.py for the style this project
follows.

Primary (MATH_PROBLEM_FRAMING scrutiny): **InterLabelGO+** dynamic weight
  Liu, Zhang, Freddolino, Bioinformatics 2024 (btae655):
    w = α + (1-α) exp(-k · ID̄),   ID̄ = max (or mean-top) sequence identity in [0,1]
    score = w · S_neural + (1-w) · S_homology
  High identity → more homology; low / no hit → more neural. Continuous,
  published, score-level (AltereGO: score fusion > embed fusion). Replaces
  under-specified HPSA softplus λ as the *primary* C operator.

Ablation (GUARDRAILS / Ontologue-PK): hard identity-bin blend — ported
VERBATIM from Ontologue-PK gogpt_blend_and_bootstrap.py (Δ=+0.073 there).
Kept for kill-test comparison, not deleted.

Bin-label remap (why the constants below differ from Ontologue-PK's source)
-----------------------------------------------------------------------------
Ontologue-PK computed identity against train using its OWN 7-bin scheme:
    {"<30", "30-50", "50-80", "80-95", "95-99.9", "100", "no_hit"}
and keyed its rule as:
    DIAMOND_PREFERRED_BINS = {"<30", "30-50", "80-95", "95-99.9", "100"}
    NEURAL_PREFERRED_BINS  = {"no_hit", "50-80"}
i.e. DIAMOND wins on confident/high-identity bins (very low identity, where
a same-family/weak hit is still informative; and very high identity, where
the hit is essentially a near-duplicate), while the neural arm wins on
ambiguous bins (no hit at all, or the murky 50-80% range).

THIS repo (pipeline/data_preprocessing.py, configs/base.yaml
data.split.identity_bins) only has 5, coarser bins:
    {"lt30", "30_50", "50_80", "ge80", "no_hit"}
Ontologue-PK's three highest-confidence bins -- "80-95", "95-99.9", "100" --
all collapse into this repo's single "ge80" bin, and its "50-80" middle bin
maps directly onto this repo's "50_80". Preserving the SAME underlying
logic (DIAMOND wins on confident/high-identity bins, the neural arm wins on
ambiguous/no-hit bins) under this repo's coarser scheme therefore gives:
    DIAMOND_PREFERRED_BINS = {"lt30", "30_50", "ge80"}
    NEURAL_PREFERRED_BINS  = {"50_80", "no_hit"}
This is a relabeling onto an already-fixed, coarser bin scheme, not a new
decision -- every bin on the source list is still accounted for under the
same side of the rule.
"""
from __future__ import annotations

import numpy as np

# Coarse 5-bin scheme (legacy preprocessing)
DIAMOND_PREFERRED_BINS_5 = {"lt30", "30_50", "ge80"}
NEURAL_PREFERRED_BINS_5 = {"50_80", "no_hit"}

# HiGO / Ontologue-PK 7-bin scheme (knn_sharp identity_bin)
DIAMOND_PREFERRED_BINS_7 = {"<30", "30-50", "80-95", "95-99.9", "100"}
NEURAL_PREFERRED_BINS_7 = {"no_hit", "50-80"}

DIAMOND_PREFERRED_BINS = DIAMOND_PREFERRED_BINS_5 | DIAMOND_PREFERRED_BINS_7
NEURAL_PREFERRED_BINS = NEURAL_PREFERRED_BINS_5 | NEURAL_PREFERRED_BINS_7


# InterLabelGO+ defaults (Liu et al. 2024); α/k selected on validation in the paper
INTERLABEL_ALPHA = 0.33
INTERLABEL_K = 3.0
# Paper uses mean of top-5 hit identities for ID̄ (not max alone)
INTERLABEL_ID_MODE = "mean_top5"
INTERLABEL_ID_TOPK = 5
# Triangulation-driven clamp: at near-identity, keep neural weight ≤ floor
# (fixes CCO 95–100 regression vs knn; still continuous — not a hard bin)
INTERLABEL_HI_ID_THR = 0.95
INTERLABEL_HI_ID_FLOOR = None  # None = disabled; set e.g. 0.15 after val sweep


def mean_top_k_identity(hits_for_ids, *, top_k: int = INTERLABEL_ID_TOPK) -> np.ndarray:
    """InterLabelGO+ ID̄: mean pident of top-k DIAMOND hits (0 if no hit)."""
    out = np.zeros(len(hits_for_ids), dtype=np.float64)
    for i, hs in enumerate(hits_for_ids):
        if not hs:
            continue
        pids = [float(h[1]) for h in hs[:top_k]]
        out[i] = float(np.mean(pids)) if pids else 0.0
    return out


def blend_identity_vector(
    ids,
    hb,
    *,
    mode: str = INTERLABEL_ID_MODE,
    top_k: int = INTERLABEL_ID_TOPK,
) -> np.ndarray:
    """Build ID̄ for InterLabelGO+ from HomologyBundle (max or mean_top_k)."""
    if mode == "max":
        return np.array([float(hb.best_pident.get(pid, 0.0)) for pid in ids], dtype=np.float64)
    hits_list = [hb.hits.get(pid) or [] for pid in ids]
    return mean_top_k_identity(hits_list, top_k=top_k)


def interlabelgo_dynamic_blend(
    S_homology: np.ndarray,
    S_neural: np.ndarray,
    max_pidents,
    *,
    alpha: float = INTERLABEL_ALPHA,
    k: float = INTERLABEL_K,
    hi_id_thr: float = INTERLABEL_HI_ID_THR,
    hi_id_floor=INTERLABEL_HI_ID_FLOOR,
) -> np.ndarray:
    """InterLabelGO+ dynamic score-level fusion (named algorithm substitute).

    w = α + (1-α) exp(-k · ID̄), ID̄ = pident/100 ∈ [0,1]
    (paper: ID̄ = mean top-5 hit identity — pass that in via max_pidents arg).
    score = w·S_neural + (1-w)·S_homology.

    Optional hi_id_floor: when ID̄ ≥ hi_id_thr, clamp w ≤ floor so high-identity
    queries stay homology-dominated (triangulation H3 CCO fix; val-tuned).
    """
    S_homology = np.asarray(S_homology, dtype=np.float64)
    S_neural = np.asarray(S_neural, dtype=np.float64)
    id_bar = np.asarray(max_pidents, dtype=np.float64).reshape(-1)
    if id_bar.max() > 1.0 + 1e-6:
        id_bar = id_bar / 100.0
    id_bar = np.clip(id_bar, 0.0, 1.0)
    if S_homology.shape != S_neural.shape or S_homology.shape[0] != len(id_bar):
        raise ValueError(
            "interlabelgo_dynamic_blend: shape mismatch -- "
            f"S_h={S_homology.shape} S_n={S_neural.shape} n_id={len(id_bar)}"
        )
    w = alpha + (1.0 - alpha) * np.exp(-k * id_bar)  # (N,)
    if hi_id_floor is not None:
        mask = id_bar >= float(hi_id_thr)
        if np.any(mask):
            w = np.where(mask, np.minimum(w, float(hi_id_floor)), w)
    print(
        f"[blend] InterLabelGO+ dynamic: α={alpha} k={k} "
        f"hi_floor={hi_id_floor}@{hi_id_thr} "
        f"w_mean={float(w.mean()):.3f} w_hiID(≥0.8)={float(w[id_bar >= 0.8].mean()) if np.any(id_bar >= 0.8) else float('nan'):.3f} "
        f"w_loID(<0.3)={float(w[id_bar < 0.3].mean()) if np.any(id_bar < 0.3) else float('nan'):.3f}",
        flush=True,
    )
    return (w[:, None] * S_neural + (1.0 - w)[:, None] * S_homology).astype(np.float32)


# Blind / low-ID bins for rare∩blind prefer (HiGO 7-bin + legacy 5-bin)
BLIND_BINS = {"no_hit", "<30", "lt30"}


def rare_blind_prefer_blend(
    S_homology: np.ndarray,
    S_neural: np.ndarray,
    identity_bins: list,
    rare_term_mask: np.ndarray,
    *,
    base: str = "interlabel",
    max_pidents=None,
    alpha: float = INTERLABEL_ALPHA,
    k: float = INTERLABEL_K,
    hi_id_thr: float = INTERLABEL_HI_ID_THR,
    hi_id_floor=INTERLABEL_HI_ID_FLOOR,
    blind_mode: str = "neural",
    rare_mode: str = "max_on_blind",
) -> np.ndarray:
    """Fit-gated rare∩blind prefer: keep InterLabelGO+/hard base, then override.

    Targets the PhD novelty stratum (low-ID / no-hit proteins and rare GO terms)
    without another architecture. Modes are val-selected; test is report-only.

    blind_mode:
      - neural: on blind bins, use S_neural
      - max: on blind bins, elementwise max(homology, neural)
      - keep: leave base blend unchanged on blind rows
    rare_mode:
      - none: no term-column override
      - max_on_blind: on blind rows ∩ rare columns, elementwise max
      - max_global: on all rows ∩ rare columns, elementwise max
    """
    S_homology = np.asarray(S_homology, dtype=np.float32)
    S_neural = np.asarray(S_neural, dtype=np.float32)
    rare = np.asarray(rare_term_mask, dtype=bool).reshape(-1)
    if rare.shape[0] != S_homology.shape[1]:
        raise ValueError(
            f"rare_blind_prefer_blend: rare_term_mask length {rare.shape[0]} != n_terms {S_homology.shape[1]}"
        )
    bins_arr = np.asarray(identity_bins)
    if base == "hard":
        out = hard_identity_bin_blend(S_homology, S_neural, identity_bins).astype(np.float32)
    else:
        if max_pidents is None:
            raise ValueError("rare_blind_prefer_blend: max_pidents required when base=interlabel")
        out = interlabelgo_dynamic_blend(
            S_homology, S_neural, max_pidents,
            alpha=alpha, k=k, hi_id_thr=hi_id_thr, hi_id_floor=hi_id_floor,
        ).astype(np.float32)

    blind = np.isin(bins_arr, list(BLIND_BINS))
    n_blind = int(blind.sum())
    if blind_mode == "neural" and n_blind:
        out[blind] = S_neural[blind]
    elif blind_mode == "max" and n_blind:
        out[blind] = np.maximum(S_homology[blind], S_neural[blind])
    elif blind_mode not in ("neural", "max", "keep"):
        raise ValueError(f"unknown blind_mode={blind_mode!r}")

    n_rare = int(rare.sum())
    if rare_mode == "max_on_blind" and n_blind and n_rare:
        out[np.ix_(blind, rare)] = np.maximum(
            S_homology[np.ix_(blind, rare)], S_neural[np.ix_(blind, rare)]
        )
    elif rare_mode == "max_global" and n_rare:
        out[:, rare] = np.maximum(S_homology[:, rare], S_neural[:, rare])
    elif rare_mode not in ("none", "max_on_blind", "max_global"):
        raise ValueError(f"unknown rare_mode={rare_mode!r}")

    print(
        f"[blend] rare_blind_prefer: base={base} blind_mode={blind_mode} rare_mode={rare_mode} "
        f"n_blind={n_blind}/{len(bins_arr)} n_rare_terms={n_rare}/{rare.shape[0]}",
        flush=True,
    )
    return out


def hard_identity_bin_blend(S_diamond: np.ndarray, S_neural: np.ndarray, identity_bins: list) -> np.ndarray:
    """Non-learned per-identity-bin hard blend (Ontologue-PK Δ=+0.073, Holm-surviving).

    Supports both the legacy 5-bin labels and knn_sharp's 7-bin labels.
    DIAMOND on confident/high (and very-low) identity; neural on no_hit / 50-80.
    """
    S_diamond = np.asarray(S_diamond)
    S_neural = np.asarray(S_neural)
    bins_arr = np.asarray(identity_bins)

    if S_diamond.shape != S_neural.shape or S_diamond.shape[0] != len(identity_bins):
        raise ValueError(
            "hard_identity_bin_blend: shape mismatch -- expected "
            f"S_diamond.shape == S_neural.shape == (len(identity_bins), n_terms) "
            f"(len(identity_bins)={len(identity_bins)}), got "
            f"S_diamond.shape={S_diamond.shape} S_neural.shape={S_neural.shape}"
        )

    use_diamond = np.isin(bins_arr, list(DIAMOND_PREFERRED_BINS))
    # Unknown bins → neural (safer than inventing a rule)
    known = np.isin(bins_arr, list(DIAMOND_PREFERRED_BINS | NEURAL_PREFERRED_BINS))
    use_diamond = use_diamond & known
    print(
        f"[blend] hard_identity_bin_blend: diamond={int(use_diamond.sum())}/"
        f"{len(use_diamond)} neural={int((~use_diamond).sum())} "
        f"(unknown_bins={int((~known).sum())})"
    )
    return np.where(use_diamond[:, None], S_diamond, S_neural)
