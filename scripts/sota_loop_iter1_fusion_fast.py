#!/usr/bin/env python3
"""Fast finish for iter-1: reuse dumped score_cache.pkl, tight InterLabelGO+ grid.

Coarse rank with non-propagated IA (fast), then cafaeval-faithful refine on top-K.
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

from pipeline.blend import (
    blend_identity_vector,
    hard_identity_bin_blend,
    interlabelgo_dynamic_blend,
)
from pipeline.cafaeval_scorer import ia_fmax_cafa
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology

HIGO_R2 = 0.7178
OUT_DIR = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter1_fusion"
)
PKL = OUT_DIR / "score_cache.pkl"


def _ia_fast(P, Y, ia) -> float:
    """Coarse IA-Fmax (no prop) for ranking only."""
    Yd = Y.toarray().astype(np.float64)
    ia = np.asarray(ia, dtype=np.float64)
    w_true = (Yd * ia[None]).sum(1)
    mask = w_true > 0
    if not mask.any():
        return 0.0
    best = 0.0
    for thr in np.linspace(0.01, 0.99, 50):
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


def _ia_cafa(P, Y, ia, c2p) -> float:
    return float(ia_fmax_cafa(P, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])


def mean_ia(dump, ids_vec, alpha, k, floor, *, cafa: bool) -> float:
    vals = []
    with redirect_stdout(io.StringIO()):
        for ns, d in dump.items():
            if ns in ("ids", "bins"):
                continue
            P = interlabelgo_dynamic_blend(
                d["Pk"], d["Ph"], ids_vec, alpha=alpha, k=k,
                hi_id_thr=0.95, hi_id_floor=floor,
            )
            if cafa:
                vals.append(_ia_cafa(P, d["Y"], d["ia"], d["c2p"]))
            else:
                vals.append(_ia_fast(P, d["Y"], d["ia"]))
    return float(np.mean(vals)) if vals else 0.0


def per_ns_cafa(dump, ids_vec, alpha, k, floor) -> dict:
    out = {}
    with redirect_stdout(io.StringIO()):
        for ns, d in dump.items():
            if ns in ("ids", "bins"):
                continue
            P = interlabelgo_dynamic_blend(
                d["Pk"], d["Ph"], ids_vec, alpha=alpha, k=k,
                hi_id_thr=0.95, hi_id_floor=floor,
            )
            hard = hard_identity_bin_blend(d["Pk"], d["Ph"], dump["bins"])
            out[ns] = {
                "primary": _ia_cafa(P, d["Y"], d["ia"], d["c2p"]),
                "knn": _ia_cafa(d["Pk"], d["Y"], d["ia"], d["c2p"]),
                "hpsa": _ia_cafa(d["Ph"], d["Y"], d["ia"], d["c2p"]),
                "hard": _ia_cafa(hard, d["Y"], d["ia"], d["c2p"]),
            }
            out[ns]["IL_beats_hard"] = out[ns]["primary"] >= out[ns]["hard"]
    return out


def main() -> int:
    assert PKL.exists(), f"missing {PKL}"
    with open(PKL, "rb") as f:
        packed = pickle.load(f)
    val_dump, test_dump = packed["val"], packed["test"]

    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    print("[fast] loading hb for identity vectors", flush=True)
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)

    id_mt5_val = blend_identity_vector(val_dump["ids"], hb, mode="mean_top5", top_k=5)
    id_max_val = blend_identity_vector(val_dump["ids"], hb, mode="max")
    id_mt5_test = blend_identity_vector(test_dump["ids"], hb, mode="mean_top5", top_k=5)
    id_max_test = blend_identity_vector(test_dump["ids"], hb, mode="max")

    # Tight grid (paper defaults + neighbors + floors from triangulation)
    alphas = [0.20, 0.25, 0.33, 0.40, 0.50]
    ks = [2.0, 3.0, 4.0, 5.0, 6.0]
    floors = [None, 0.10, 0.15, 0.20]
    modes = [
        ("mean_top5", id_mt5_val, id_mt5_test),
        ("max", id_max_val, id_max_test),
    ]

    coarse = []
    print("[fast] coarse rank (no prop)", flush=True)
    for mode_name, id_v, id_t in modes:
        for alpha, k, floor in product(alphas, ks, floors):
            v = mean_ia(val_dump, id_v, alpha, k, floor, cafa=False)
            coarse.append({
                "mode": mode_name, "alpha": alpha, "k": k, "hi_floor": floor,
                "val_fast": v, "id_val": id_v, "id_test": id_t,
            })
            print(f"  coarse {mode_name} α={alpha} k={k} floor={floor} -> {v:.4f}", flush=True)

    coarse.sort(key=lambda r: -r["val_fast"])
    top = coarse[:12]
    print(f"[fast] refining top-{len(top)} with cafaeval", flush=True)
    best = None
    refined = []
    for r in top:
        v = mean_ia(val_dump, r["id_val"], r["alpha"], r["k"], r["hi_floor"], cafa=True)
        row = {k: r[k] for k in ("mode", "alpha", "k", "hi_floor")}
        row["val_cafa"] = v
        refined.append(row)
        print(f"  cafa {row} ", flush=True)
        if best is None or v > best["val_cafa"]:
            best = {**row, "id_test": r["id_test"], "id_val": r["id_val"]}

    print(f"[fast] BEST val cafaeval: { {k:best[k] for k in best if k not in ('id_test','id_val')} }", flush=True)
    test_ia = mean_ia(
        test_dump, best["id_test"], best["alpha"], best["k"], best["hi_floor"], cafa=True,
    )
    per = per_ns_cafa(test_dump, best["id_test"], best["alpha"], best["k"], best["hi_floor"])
    gap = test_ia - HIGO_R2
    result = {
        "iter": 1,
        "method": "val-tuned InterLabelGO+ (mean_top5/max + hi_id_floor) on frozen HPSA; cafaeval IA",
        "best_val": {k: best[k] for k in ("mode", "alpha", "k", "hi_floor", "val_cafa")},
        "test_ia_fw_mean_primary": test_ia,
        "gap_vs_higo_r2": gap,
        "per_ns_test": per,
        "bars": {"higo_r2": HIGO_R2, "higo_r2_knn": 0.7206, "gogpt_beam": 0.6866},
        "passed": bool(test_ia >= HIGO_R2),
        "sota_claim_allowed": bool(test_ia >= HIGO_R2),
        "next_if_fail": "Schmirler live LoRA (pipeline/lora_live.py)",
        "coarse_top": refined,
    }
    (OUT_DIR / "iter1_fusion_result.json").write_text(json.dumps(result, indent=2))
    (OUT_DIR / "winning_fusion.json").write_text(json.dumps({
        "interlabel_alpha": best["alpha"],
        "interlabel_k": best["k"],
        "interlabel_id_mode": best["mode"],
        "interlabel_id_topk": 5,
        "interlabel_hi_id_thr": 0.95,
        "interlabel_hi_id_floor": best["hi_floor"],
    }, indent=2))
    (OUT_DIR / "claim_gate.json").write_text(json.dumps({
        "bars": result["bars"],
        "passed": result["passed"],
        "sota_claim_allowed": result["sota_claim_allowed"],
        "checks": {
            "claim_ia_fw_mean": test_ia,
            "gaps": {"vs_higo_r2": gap},
            "eval_test": {"ia_fw_mean_primary": test_ia, "per_ns": per},
            "fusion_params": result["best_val"],
        },
        "note": "Iter-1 fusion optimize; cafaeval-faithful. Multi-seed still required for paper claim.",
    }, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(f"[fast] test IA-Fw={test_ia:.4f} gap={gap:+.4f} passed={result['passed']}", flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
