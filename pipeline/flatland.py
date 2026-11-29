"""Flatland / Spaceland triangulation — Abbott-inspired homology-orthogonal lift.

Conceptual frame (Edwin Abbott, *Flatland*, 1884)
-------------------------------------------------
Flatland is the sequence-homology plane. DIAMOND / nearest-neighbor transfer
lives entirely inside it: if two proteins look alike in sequence space, their
annotations transfer. Lineland is flatter still — the frequency prior (TRIV)
that only knows annotation depth. Spaceland is the orthogonal *height*
dimension: function signal that cannot be read from sequence identity alone.

A Sphere visiting Flatland appears to Flatlanders as a mysterious expanding
circle — a changing cross-section of something they cannot name. Likewise, a
neural head that only recapitulates DIAMOND will look "good" on overall Fmax
while contributing zero height. The revolutionary claim this module enforces
is falsifiable and narrow:

    A model is Spaceland-positive IFF its homology-orthogonal residual
    (clip(neural - flatland, 0)) carries real signal on Flatland-blind
    strata (no_hit / low-identity / diamond-mass≈0), especially on rare GO
    terms — not merely on the homology-dominated ge80 bulk.

This is deliberately NOT a learned blend gate (forbidden by GUARDRAILS.md).
It is a measurement and a residual score matrix that evaluate.py can put
beside the existing Ontologue-PK hard identity-bin blend. Both views are
reported; neither overwrites the other.

Also: print_quantified_state() — Abbott's lesson that inhabitants only
perceive what their dimension allows. Every transform must print the
measurable state (shape, moments, sparsity, finite fraction) so a silent
collapse into Flatland (all-zero DIAMOND, OOM-skipped STLE, etc.) cannot
hide inside an unverified "Done." banner.

Flat function module, print-instrumented, matching pipeline/config.py style.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

# Bins where Flatland (homology) is weak or absent — the Spaceland quadrant.
# Contrasts with pipeline/blend.py's Ontologue-PK rule, which prefers DIAMOND
# even on lt30. Both views are reported; this set is for residual triangulation.
FLATLAND_BLIND_BINS = frozenset({"no_hit", "lt30"})
# Bins where Flatland should dominate if the prior is healthy.
FLATLAND_STRONG_BINS = frozenset({"ge80", "30_50"})
TOPK_REDUNDANCY = 20
DIAMOND_MASS_EPS = 1e-8


def print_quantified_state(
    stage: str,
    name: str,
    arr,
    *,
    extras: Optional[dict] = None,
) -> dict:
    """Print and return quantified state of an array/tensor at a transform.

    Every pipeline transform that changes data should call this so collapses
    (all-zero, NaN flood, shape blow-up, sparsity cliff) are visible in the
    log — the Flatland discipline of refusing to claim what was not measured.
    """
    try:
        import torch
        if isinstance(arr, torch.Tensor):
            arr_np = arr.detach().float().cpu().numpy()
        else:
            arr_np = np.asarray(arr)
    except Exception:
        arr_np = np.asarray(arr)

    if arr_np.size == 0:
        state = {
            "stage": stage,
            "name": name,
            "shape": list(arr_np.shape),
            "size": 0,
            "empty": True,
        }
        print(f"[flatland] state stage={stage} name={name} EMPTY shape={arr_np.shape}")
        if extras:
            print(f"[flatland]   extras={extras}")
        return state

    flat = arr_np.ravel().astype(np.float64, copy=False)
    finite = np.isfinite(flat)
    n_finite = int(finite.sum())
    n = int(flat.size)
    finite_vals = flat[finite] if n_finite else np.asarray([0.0])
    n_zero = int(np.isclose(finite_vals, 0.0).sum()) if n_finite else 0
    state = {
        "stage": stage,
        "name": name,
        "shape": list(arr_np.shape),
        "dtype": str(arr_np.dtype),
        "size": n,
        "finite_frac": float(n_finite / n) if n else 0.0,
        "mean": float(finite_vals.mean()) if n_finite else float("nan"),
        "std": float(finite_vals.std()) if n_finite else float("nan"),
        "min": float(finite_vals.min()) if n_finite else float("nan"),
        "max": float(finite_vals.max()) if n_finite else float("nan"),
        "l2_mean_row": _row_l2_mean(arr_np),
        "sparsity": float(n_zero / n_finite) if n_finite else 1.0,
        "nnz": int(n_finite - n_zero),
    }
    if extras:
        state["extras"] = {k: _jsonable(v) for k, v in extras.items()}

    print(
        f"[flatland] state stage={stage} name={name} "
        f"shape={state['shape']} dtype={state['dtype']} "
        f"mean={state['mean']:.6g} std={state['std']:.6g} "
        f"min={state['min']:.6g} max={state['max']:.6g} "
        f"sparsity={state['sparsity']:.4f} nnz={state['nnz']} "
        f"finite_frac={state['finite_frac']:.4f} l2_mean_row={state['l2_mean_row']:.6g}"
    )
    if extras:
        print(f"[flatland]   extras={state['extras']}")
    return state


def _row_l2_mean(arr: np.ndarray) -> float:
    if arr.ndim < 2 or arr.shape[0] == 0:
        flat = arr.ravel().astype(np.float64, copy=False)
        finite = flat[np.isfinite(flat)]
        return float(np.linalg.norm(finite)) if finite.size else 0.0
    rows = arr.reshape(arr.shape[0], -1).astype(np.float64, copy=False)
    norms = np.linalg.norm(np.nan_to_num(rows, nan=0.0), axis=1)
    return float(norms.mean()) if norms.size else 0.0


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, set):
        return sorted(v)
    return v


def spaceland_residual(S_neural: np.ndarray, S_flatland: np.ndarray) -> np.ndarray:
    """Height Flatland cannot see: clip(neural - flatland, min=0).

    Positive only where the neural arm exceeds homology transfer. A residual
    that is near-zero everywhere means the neural arm is still Flatland in
    disguise — overall Fmax may look fine while Spaceland height is absent.
    """
    S_neural = np.asarray(S_neural, dtype=np.float32)
    S_flatland = np.asarray(S_flatland, dtype=np.float32)
    if S_neural.shape != S_flatland.shape:
        raise ValueError(
            f"spaceland_residual: shape mismatch neural={S_neural.shape} flatland={S_flatland.shape}"
        )
    R = np.clip(S_neural - S_flatland, 0.0, None)
    print_quantified_state(
        "spaceland",
        "residual_clip(neural-flatland,0)",
        R,
        extras={
            "neural_gt_flatland_frac": float((S_neural > S_flatland).mean()),
            "residual_mass_frac_of_neural": float(R.sum() / (S_neural.sum() + 1e-12)),
        },
    )
    return R


def flatland_blind_protein_mask(
    identity_bins,
    S_flatland: np.ndarray,
    *,
    include_bins: frozenset = FLATLAND_BLIND_BINS,
) -> np.ndarray:
    """Proteins where Flatland is blind: bin in {no_hit, lt30} OR diamond mass≈0."""
    bins_arr = np.asarray(identity_bins)
    S_flatland = np.asarray(S_flatland)
    bin_blind = np.isin(bins_arr, list(include_bins))
    mass = S_flatland.sum(axis=1)
    mass_blind = mass <= DIAMOND_MASS_EPS
    mask = bin_blind | mass_blind
    print(
        f"[flatland] blind_mask: n={len(mask)} bin_blind={int(bin_blind.sum())} "
        f"mass_blind={int(mass_blind.sum())} union={int(mask.sum())} "
        f"bins={sorted(include_bins)} diamond_mass mean={float(mass.mean()):.6g} "
        f"median={float(np.median(mass)):.6g} frac_zero_mass={float(mass_blind.mean()):.4f}"
    )
    return mask


def topk_jaccard_redundancy(S_a: np.ndarray, S_b: np.ndarray, k: int = TOPK_REDUNDANCY) -> dict:
    """Per-row top-k set Jaccard between two score matrices; high => Flatland echo."""
    S_a = np.asarray(S_a)
    S_b = np.asarray(S_b)
    n, n_terms = S_a.shape
    k_eff = min(k, n_terms)
    jaccards = np.empty(n, dtype=np.float64)
    for i in range(n):
        a_idx = set(np.argpartition(S_a[i], -k_eff)[-k_eff:].tolist())
        b_idx = set(np.argpartition(S_b[i], -k_eff)[-k_eff:].tolist())
        union = a_idx | b_idx
        jaccards[i] = (len(a_idx & b_idx) / len(union)) if union else 0.0
    out = {
        "k": k_eff,
        "mean_jaccard": float(jaccards.mean()),
        "median_jaccard": float(np.median(jaccards)),
        "p90_jaccard": float(np.percentile(jaccards, 90)),
    }
    print(
        f"[flatland] redundancy top-{k_eff}: mean_jaccard={out['mean_jaccard']:.4f} "
        f"median={out['median_jaccard']:.4f} p90={out['p90_jaccard']:.4f} "
        "(high => neural is Flatland echo; low => candidate Spaceland height)"
    )
    return out


def _safe_metric(fn: Callable, y_true: np.ndarray, y_score: np.ndarray, label: str):
    try:
        value = fn(y_true, y_score)
        print(f"[flatland] metric {label}={value}")
        return value
    except Exception as exc:
        print(f"[flatland] metric {label} FAILED: {exc}")
        return None


def _subset_score(y_true, y_score, row_mask, metric_fns: dict, tag: str) -> dict:
    n = int(np.asarray(row_mask).sum())
    if n == 0:
        print(f"[flatland] subset={tag}: EMPTY (0 rows) -- skipping metrics")
        return {"n": 0, "status": "empty"}
    yt = y_true[row_mask]
    ys = y_score[row_mask]
    print_quantified_state("spaceland_subset", f"{tag}/y_score", ys, extras={"n_proteins": n})
    row = {"n": n}
    for name, fn in metric_fns.items():
        row[name] = _safe_metric(fn, yt, ys, f"{tag}.{name}")
    return row


def triangulate_spaceland(
    y_true: np.ndarray,
    S_neural: np.ndarray,
    S_flatland: np.ndarray,
    identity_bins,
    metric_fns: dict,
    *,
    term_freq_buckets: Optional[dict] = None,
    neural_name: str = "neural",
) -> dict:
    """Run the Spaceland residual triangulation and print every quantified gate.

    Returns a nested dict suitable for eval_metrics.json under key
    `spaceland_triangulation`. Does not mutate inputs. Never fabricates a
    side — caller must only invoke when both matrices exist.
    """
    y_true = np.asarray(y_true)
    S_neural = np.asarray(S_neural, dtype=np.float32)
    S_flatland = np.asarray(S_flatland, dtype=np.float32)
    bins_arr = np.asarray(identity_bins)

    print(
        f"\n[flatland] === Spaceland triangulation for arm={neural_name!r} "
        f"(Abbott: height orthogonal to the homology plane) ==="
    )
    print_quantified_state("spaceland", f"{neural_name}/scores", S_neural)
    print_quantified_state(
        "spaceland",
        "flatland/diamond_scores",
        S_flatland,
        extras={
            "frac_allzero_rows": float((S_flatland.sum(axis=1) <= DIAMOND_MASS_EPS).mean()),
            "mean_terms_fired_per_row": float((S_flatland > 0).sum(axis=1).mean()),
        },
    )

    residual = spaceland_residual(S_neural, S_flatland)
    redundancy = topk_jaccard_redundancy(S_neural, S_flatland)
    blind = flatland_blind_protein_mask(bins_arr, S_flatland)
    strong = np.isin(bins_arr, list(FLATLAND_STRONG_BINS))

    out: dict = {
        "neural_name": neural_name,
        "flatland_blind_bins": sorted(FLATLAND_BLIND_BINS),
        "flatland_strong_bins": sorted(FLATLAND_STRONG_BINS),
        "redundancy_topk_jaccard": redundancy,
        "residual_mass_frac_of_neural": float(residual.sum() / (S_neural.sum() + 1e-12)),
        "n_blind": int(blind.sum()),
        "n_strong": int(strong.sum()),
    }

    # Gate A: does residual alone carry any signal on the full set?
    out["residual_full"] = _subset_score(y_true, residual, np.ones(len(bins_arr), dtype=bool), metric_fns, "residual_full")
    # Gate B: neural on Flatland-blind proteins only (the Sphere's shadow).
    out["neural_on_blind"] = _subset_score(y_true, S_neural, blind, metric_fns, "neural_on_blind")
    out["flatland_on_blind"] = _subset_score(y_true, S_flatland, blind, metric_fns, "flatland_on_blind")
    out["residual_on_blind"] = _subset_score(y_true, residual, blind, metric_fns, "residual_on_blind")
    # Gate C: sanity — on strong Flatland bins, residual should NOT need to win.
    out["neural_on_strong"] = _subset_score(y_true, S_neural, strong, metric_fns, "neural_on_strong")
    out["flatland_on_strong"] = _subset_score(y_true, S_flatland, strong, metric_fns, "flatland_on_strong")

    # Gate D: rare ∩ blind — the load-bearing revolutionary quadrant.
    rare_cols = None
    if term_freq_buckets and "rare" in term_freq_buckets:
        rare_cols = term_freq_buckets["rare"].get("col_indices") or term_freq_buckets["rare"].get("indices")
    if rare_cols is not None and len(rare_cols) > 0:
        rare_cols = np.asarray(rare_cols, dtype=int)
        yt_rare = y_true[:, rare_cols]
        ys_res_rare = residual[:, rare_cols]
        ys_neu_rare = S_neural[:, rare_cols]
        ys_flt_rare = S_flatland[:, rare_cols]
        print(
            f"[flatland] rare∩blind gate: n_rare_terms={len(rare_cols)} "
            f"n_blind_proteins={int(blind.sum())}"
        )
        out["residual_rare_on_blind"] = _subset_score(
            yt_rare, ys_res_rare, blind, metric_fns, "residual_rare_on_blind"
        )
        out["neural_rare_on_blind"] = _subset_score(
            yt_rare, ys_neu_rare, blind, metric_fns, "neural_rare_on_blind"
        )
        out["flatland_rare_on_blind"] = _subset_score(
            yt_rare, ys_flt_rare, blind, metric_fns, "flatland_rare_on_blind"
        )
    else:
        print("[flatland] rare∩blind gate: SKIPPED (no term_freq_buckets['rare'] col indices)")
        out["residual_rare_on_blind"] = {"status": "skipped", "reason": "no rare bucket indices"}

    # Verdict — printed, never silent. Conservative: need residual_on_blind
    # Fmax strictly above flatland_on_blind Fmax when both are numeric.
    # HARD GATE: if Flatland itself is broken (almost all diamond rows empty),
    # a residual "win" is meaningless — Wave5 saw diamond Fmax≈0.002; that is
    # a plane bug, not Spaceland height. Refuse the positive verdict.
    frac_zero_flat = float((S_flatland.sum(axis=1) <= DIAMOND_MASS_EPS).mean())
    flatland_plane_broken = bool(frac_zero_flat > 0.90)
    out["flatland_plane_broken"] = flatland_plane_broken
    out["frac_allzero_flatland_rows"] = frac_zero_flat

    neu_f = (out.get("residual_on_blind") or {}).get("fmax")
    flt_f = (out.get("flatland_on_blind") or {}).get("fmax")
    rare_f = (out.get("residual_rare_on_blind") or {}).get("fmax")
    if isinstance(neu_f, (int, float)) and isinstance(flt_f, (int, float)):
        beats_flatland_on_blind = bool(neu_f > flt_f)
    else:
        beats_flatland_on_blind = None
    low_echo = bool(redundancy["mean_jaccard"] < 0.5)
    spaceland_positive = bool(
        (not flatland_plane_broken)
        and beats_flatland_on_blind is True
        and low_echo
    )
    verdict = {
        "flatland_plane_broken": flatland_plane_broken,
        "frac_allzero_flatland_rows": frac_zero_flat,
        "beats_flatland_on_blind": beats_flatland_on_blind,
        "low_flatland_echo": low_echo,
        "residual_on_blind_fmax": neu_f,
        "flatland_on_blind_fmax": flt_f,
        "residual_rare_on_blind_fmax": rare_f,
        "spaceland_positive_candidate": spaceland_positive,
    }
    out["verdict"] = verdict
    print(
        f"[flatland] VERDICT arm={neural_name!r}: "
        f"spaceland_positive_candidate={verdict['spaceland_positive_candidate']} "
        f"(residual_blind_fmax={neu_f} vs flatland_blind_fmax={flt_f}, "
        f"low_echo={low_echo}, rare_blind_residual_fmax={rare_f}, "
        f"flatland_plane_broken={flatland_plane_broken} frac_zero_rows={frac_zero_flat:.4f})"
    )
    if flatland_plane_broken:
        print(
            "[flatland] FLATLAND PLANE BROKEN: >90% of diamond rows are all-zero. "
            "Fix best_hit_train_id / protein_id alignment before any Spaceland claim. "
            "A residual 'win' against a null plane is not height — it is an empty sky."
        )
    elif verdict["spaceland_positive_candidate"]:
        print(
            "[flatland] Sphere detected: residual height on Flatland-blind strata "
            "beats homology transfer and is not a DIAMOND echo. Hold to multi-seed/"
            "Holm before any revolutionary claim (GUARDRAILS.md)."
        )
    else:
        print(
            "[flatland] Still Flatland (or unscored): neural arm has not demonstrated "
            "homology-orthogonal height on blind strata. Do NOT write a novelty claim."
        )
    return out


def spaceland_prefer_blend(
    S_flatland: np.ndarray,
    S_neural: np.ndarray,
    identity_bins,
) -> np.ndarray:
    """Non-learned Spaceland-first blend (measurement arm, not a replacement
    for pipeline/blend.py's Ontologue-PK rule).

    Prefer neural on Flatland-blind bins {no_hit, lt30}; prefer Flatland on
    strong bins; on 50_80 use element-wise max (union), never a learned gate.
    Reported alongside the PK blend for triangulation — Abbott's point that
    two projections of the same object can disagree until height is named.
    """
    S_flatland = np.asarray(S_flatland)
    S_neural = np.asarray(S_neural)
    bins_arr = np.asarray(identity_bins)
    if S_flatland.shape != S_neural.shape or S_flatland.shape[0] != len(identity_bins):
        raise ValueError("spaceland_prefer_blend: shape mismatch")

    use_neural = np.isin(bins_arr, list(FLATLAND_BLIND_BINS))
    use_flat = np.isin(bins_arr, list(FLATLAND_STRONG_BINS))
    out = np.maximum(S_flatland, S_neural).astype(np.float32, copy=True)
    out[use_neural] = S_neural[use_neural]
    out[use_flat] = S_flatland[use_flat]
    print(
        f"[flatland] spaceland_prefer_blend: neural-preferred={int(use_neural.sum())} "
        f"flatland-preferred={int(use_flat.sum())} union-max-elsewhere="
        f"{int((~use_neural & ~use_flat).sum())} / {len(bins_arr)}"
    )
    print_quantified_state("spaceland", "spaceland_prefer_blend", out)
    return out
