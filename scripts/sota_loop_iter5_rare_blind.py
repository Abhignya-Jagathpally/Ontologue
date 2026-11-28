#!/usr/bin/env python3
"""Iter5: fit-gated rare∩blind prefer blend on dumped score_cache (no retrain).

Val-selects (blind_mode, rare_mode, α, k, hi_id_floor) to maximize mean IA-Fw,
then reports test + blind-bin / rare-term residual diagnostics vs knn and IL.

Uses phase1_sota_iter1_fusion/score_cache.pkl probabilities (Pk, Ph) — same
metric spine as the SOTA loop. Does NOT invent architecture.
"""
from __future__ import annotations

import io
import json
import pickle
import sys
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.blend import (  # noqa: E402
    blend_identity_vector,
    hard_identity_bin_blend,
    interlabelgo_dynamic_blend,
    rare_blind_prefer_blend,
    BLIND_BINS,
)
from pipeline.cafaeval_scorer import ia_fmax_cafa  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology  # noqa: E402
from pipeline.data_loading import build_data_bundle  # noqa: E402
from pipeline.triangulation import term_rarity_masks  # noqa: E402

HIGO_R2 = 0.7178
INTERNAL_KNN = 0.6974
OUT_DIR = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter5_rare_blind"
)
PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter1_fusion/score_cache.pkl"
)
BUNDLE_PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/v2_cache/databundle_8952ee31c350.pkl"
)


def _ia_cafa(P, Y, ia, c2p) -> float:
    return float(ia_fmax_cafa(P, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])


def _ia_fast(P, Y, ia) -> float:
    Yd = np.asarray(Y.toarray() if hasattr(Y, "toarray") else Y, dtype=np.float64)
    ia = np.asarray(ia, dtype=np.float64)
    w_true = (Yd * ia[None]).sum(1)
    mask = w_true > 0
    if not mask.any():
        return 0.0
    best = 0.0
    for thr in np.linspace(0.01, 0.99, 40):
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


def _mean_ia(dump_split, ids_vec, bins, rare_by_ns, cfg, *, cafa: bool) -> float:
    vals = []
    with redirect_stdout(io.StringIO()):
        for ns, d in dump_split.items():
            if ns in ("ids", "bins"):
                continue
            P = rare_blind_prefer_blend(
                d["Pk"], d["Ph"], bins, rare_by_ns[ns],
                base="interlabel", max_pidents=ids_vec,
                alpha=cfg["alpha"], k=cfg["k"], hi_id_floor=cfg["floor"],
                blind_mode=cfg["blind_mode"], rare_mode=cfg["rare_mode"],
            )
            if cafa:
                vals.append(_ia_cafa(P, d["Y"], d["ia"], d["c2p"]))
            else:
                vals.append(_ia_fast(P, d["Y"], d["ia"]))
    return float(np.mean(vals)) if vals else 0.0


def _per_ns_report(dump_split, ids_vec, bins, rare_by_ns, cfg) -> dict:
    out = {}
    blind = np.isin(np.asarray(bins), list(BLIND_BINS))
    with redirect_stdout(io.StringIO()):
        for ns, d in dump_split.items():
            if ns in ("ids", "bins"):
                continue
            P = rare_blind_prefer_blend(
                d["Pk"], d["Ph"], bins, rare_by_ns[ns],
                base="interlabel", max_pidents=ids_vec,
                alpha=cfg["alpha"], k=cfg["k"], hi_id_floor=cfg["floor"],
                blind_mode=cfg["blind_mode"], rare_mode=cfg["rare_mode"],
            )
            P_il = interlabelgo_dynamic_blend(
                d["Pk"], d["Ph"], ids_vec,
                alpha=cfg["alpha"], k=cfg["k"], hi_id_floor=cfg["floor"],
            )
            hard = hard_identity_bin_blend(d["Pk"], d["Ph"], bins)
            Y, ia, c2p = d["Y"], d["ia"], d["c2p"]
            row = {
                "primary": _ia_cafa(P, Y, ia, c2p),
                "interlabel": _ia_cafa(P_il, Y, ia, c2p),
                "knn": _ia_cafa(d["Pk"], Y, ia, c2p),
                "hpsa": _ia_cafa(d["Ph"], Y, ia, c2p),
                "hard": _ia_cafa(hard, Y, ia, c2p),
            }
            # Blind-protein residual diagnostic (neural height vs homology plane)
            if blind.any():
                row["blind_primary"] = _ia_cafa(P[blind], Y[blind], ia, c2p)
                row["blind_knn"] = _ia_cafa(d["Pk"][blind], Y[blind], ia, c2p)
                row["blind_hpsa"] = _ia_cafa(d["Ph"][blind], Y[blind], ia, c2p)
                rare = rare_by_ns[ns]
                if rare.any():
                    # rare columns only on blind proteins
                    row["rare_blind_primary"] = _ia_cafa(
                        P[np.ix_(blind, rare)], Y[np.ix_(blind, rare)], ia[rare],
                        # parent index not aligned for subset — use fast IA
                        c2p,
                    ) if False else _ia_fast(
                        P[np.ix_(blind, rare)], Y[np.ix_(blind, rare)], ia[rare]
                    )
                    row["rare_blind_knn"] = _ia_fast(
                        d["Pk"][np.ix_(blind, rare)], Y[np.ix_(blind, rare)], ia[rare]
                    )
                    row["rare_blind_hpsa"] = _ia_fast(
                        d["Ph"][np.ix_(blind, rare)], Y[np.ix_(blind, rare)], ia[rare]
                    )
            out[ns] = row
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[iter5] loading score_cache {PKL}", flush=True)
    dump = pickle.load(open(PKL, "rb"))
    print(f"[iter5] loading databundle {BUNDLE_PKL}", flush=True)
    bundle = pickle.load(open(BUNDLE_PKL, "rb"))

    rare_by_ns = {}
    for ns in ("MFO", "BPO", "CCO"):
        Ytr = bundle.labels(bundle.train, ns)
        masks = term_rarity_masks(Ytr)
        rare_by_ns[ns] = np.asarray(masks["rare"], dtype=bool)
        print(f"[iter5] {ns}: rare_terms={int(rare_by_ns[ns].sum())}/{rare_by_ns[ns].size}", flush=True)

    # Identity vectors for InterLabelGO+ — rebuild DIAMOND hb (cached under v2_cache if warm)
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    print("[iter5] building sharpened homology for ID̄ (mean_top5)", flush=True)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)

    ids_val = blend_identity_vector(dump["val"]["ids"], hb, mode="mean_top5", top_k=5)
    ids_test = blend_identity_vector(dump["test"]["ids"], hb, mode="mean_top5", top_k=5)
    bins_val, bins_test = dump["val"]["bins"], dump["test"]["bins"]

    # Fit-gate ONLY the rare∩blind axes; freeze IL α/k/floor from iter1 winning_fusion
    win_path = Path(
        "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
        "phase1_sota_iter1_fusion/winning_fusion.json"
    )
    if win_path.exists():
        win = json.loads(win_path.read_text())
        alpha = float(win.get("interlabel_alpha", 0.33))
        k = float(win.get("interlabel_k", 3.0))
        floor = win.get("interlabel_hi_id_floor", 0.15)
    else:
        alpha, k, floor = 0.33, 3.0, 0.15
    print(f"[iter5] frozen IL α={alpha} k={k} floor={floor} from {win_path.name if win_path.exists() else 'defaults'}", flush=True)

    grid = []
    for blind_mode, rare_mode in product(
        ("neural", "max", "keep"),
        ("none", "max_on_blind", "max_global"),
    ):
        grid.append({
            "blind_mode": blind_mode, "rare_mode": rare_mode,
            "alpha": alpha, "k": k, "floor": floor,
        })

    # Full cafaeval on the small 9-cand grid (val) — no coarse/fast shortcut needed
    print(f"[iter5] val cafaeval sweep n={len(grid)}", flush=True)
    refined = []
    for g in grid:
        v = _mean_ia(dump["val"], ids_val, bins_val, rare_by_ns, g, cafa=True)
        refined.append((v, g))
        print(f"[iter5] val_cafa={v:.4f} cfg={g}", flush=True)
    refined.sort(key=lambda t: t[0], reverse=True)
    best_val, best_cfg = refined[0]

    # Baseline = keep/none (pure InterLabelGO+ at same α/k/floor)
    base_cfg = {"blind_mode": "keep", "rare_mode": "none", "alpha": alpha, "k": k, "floor": floor}
    base_val = next(v for v, g in refined if g["blind_mode"] == "keep" and g["rare_mode"] == "none")
    base_test = _mean_ia(dump["test"], ids_test, bins_test, rare_by_ns, base_cfg, cafa=True)

    print(f"[iter5] TEST scoring best_cfg={best_cfg}", flush=True)
    test_mean = _mean_ia(dump["test"], ids_test, bins_test, rare_by_ns, best_cfg, cafa=True)
    per_ns = _per_ns_report(dump["test"], ids_test, bins_test, rare_by_ns, best_cfg)

    result = {
        "iter": 5,
        "method": "rare∩blind prefer blend (val-gated) on iter1 score_cache",
        "best_cfg": best_cfg,
        "val_ia_fw_mean_primary": best_val,
        "val_ia_fw_mean_il_baseline": base_val,
        "test_ia_fw_mean_primary": test_mean,
        "test_ia_fw_mean_il_baseline": base_test,
        "gap_vs_higo_r2": test_mean - HIGO_R2,
        "gap_vs_internal_knn": test_mean - INTERNAL_KNN,
        "per_ns_test": per_ns,
        "passed": test_mean >= HIGO_R2,
        "sota_claim_allowed": False,
        "note": "sota_claim_allowed stays false until claim_gate multi-seed+Holm+ablations pass",
    }
    out_path = OUT_DIR / "iter5_rare_blind_result.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(
        f"[iter5] wrote {out_path} test_ia={test_mean:.4f} gap_higo={test_mean-HIGO_R2:+.4f} "
        f"vs_il_base={test_mean-base_test:+.4f}",
        flush=True,
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
