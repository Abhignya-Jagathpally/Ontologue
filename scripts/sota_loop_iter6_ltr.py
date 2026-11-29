#!/usr/bin/env python3
"""Iter6: GOLabeler-style scalar LTR over knn / HPSA / InterPro2GO priors.

Val-selects nonneg weights (sum=1) per namespace to max IA-Fw (fast grid),
then reports test cafaeval. Dense ge80 bins force knn weight=1 (no regression).
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.cafaeval_scorer import ia_fmax_cafa
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import build_sharpened_homology
from pipeline.rag_langgraph import interpro2go_prior_matrix, load_interpro2go
from pipeline.sparse_router import DENSE_BINS

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter6_ltr"
)
PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/score_cache.pkl"
)
HIGO = 0.7178


def _ia_fast(P, Yd, ia) -> float:
    ia = np.asarray(ia, dtype=np.float32)
    P = np.asarray(P, dtype=np.float32)
    w_true = (Yd * ia[None]).sum(1)
    mask = w_true > 0
    if not mask.any():
        return 0.0
    best = 0.0
    for thr in np.linspace(0.01, 0.99, 20):
        pred = (P >= thr).astype(np.float32)
        tp = (pred * Yd * ia[None]).sum(1)
        pr = (pred * ia[None]).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(pr > 0, tp / pr, 0.0)
            rec = np.where(w_true > 0, tp / w_true, 0.0)
        p, r = float(prec[mask].mean()), float(rec[mask].mean())
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        best = max(best, f)
    return best


def _gated_mix(Pk, Ph, Pi, w, dense_mask):
    out = (w[0] * Pk + w[1] * Ph + w[2] * Pi).astype(np.float32)
    if dense_mask.any():
        out[dense_mask] = Pk[dense_mask]
    return out


def _weight_grid(step=0.25):
    vals = np.arange(0.0, 1.0 + 1e-9, step)
    for a, b, c in product(vals, repeat=3):
        if abs(a + b + c - 1.0) < 1e-6:
            yield (float(a), float(b), float(c))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dump = pickle.load(open(PKL, "rb"))
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    bundle = build_data_bundle(cfg)
    _ = build_sharpened_homology(cfg, bundle)  # ensure cache warm / parity
    ipr2go = load_interpro2go()

    report = {"iter": 6, "method": "scalar_ltr_knn_hpsa_ipr2go_dense_gated", "per_ns": {}}
    test_ias = []

    for ns in ("MFO", "BPO", "CCO"):
        print(f"[iter6] {ns} LTR grid...", flush=True)
        vocab = bundle.vocab[ns]
        dv = dump["val"][ns]
        Pk_v, Ph_v, Y_v, ia = dv["Pk"], dv["Ph"], dv["Y"], dv["ia"]
        Yd_v = Y_v.toarray().astype(np.float32)
        bins_v = list(dump["val"]["bins"])
        dense_v = np.isin(np.asarray(bins_v), list(DENSE_BINS))
        Pi_v = interpro2go_prior_matrix(bundle.val.interpro, vocab, ipr2go, conf=0.55)

        best_w, best_val = (1.0, 0.0, 0.0), -1.0
        for w in _weight_grid(0.25):
            P = _gated_mix(Pk_v, Ph_v, Pi_v, w, dense_v)
            s = _ia_fast(P, Yd_v, ia)
            if s > best_val:
                best_val, best_w = s, w
        print(f"[iter6] {ns} val best w={best_w} IA={best_val:.4f}", flush=True)

        dt = dump["test"][ns]
        Pk_t, Ph_t, Y_t, ia_t, c2p = dt["Pk"], dt["Ph"], dt["Y"], dt["ia"], dt["c2p"]
        bins_t = list(dump["test"]["bins"])
        dense_t = np.isin(np.asarray(bins_t), list(DENSE_BINS))
        Pi_t = interpro2go_prior_matrix(bundle.test.interpro, vocab, ipr2go, conf=0.55)
        P_t = _gated_mix(Pk_t, Ph_t, Pi_t, best_w, dense_t)

        print(f"[iter6] {ns} cafaeval...", flush=True)
        ia_cafa = float(
            ia_fmax_cafa(P_t, Y_t, ia_t, child_to_parents=c2p, propagate=True)["ia_fmax"]
        )
        knn_cafa = float(
            ia_fmax_cafa(Pk_t, Y_t, ia_t, child_to_parents=c2p, propagate=True)["ia_fmax"]
        )
        row = {
            "w_knn": best_w[0], "w_hpsa": best_w[1], "w_ipr": best_w[2],
            "val_ia_fast": best_val,
            "test_ia_cafa": ia_cafa,
            "test_knn_cafa": knn_cafa,
        }
        report["per_ns"][ns] = row
        test_ias.append(ia_cafa)
        print(f"[iter6] {ns} test cafaeval={ia_cafa:.4f} knn={knn_cafa:.4f}", flush=True)
        del Yd_v

    mean_ia = float(np.mean(test_ias))
    report["test_ia_fw_mean_primary"] = mean_ia
    report["gap_vs_higo_r2"] = mean_ia - HIGO
    report["passed"] = mean_ia > HIGO
    report["sota_claim_allowed"] = False
    (OUT / "iter6_result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "test_ia_fw_mean_primary": mean_ia,
        "gap_vs_higo_r2": mean_ia - HIGO,
        "per_ns": {ns: report["per_ns"][ns]["test_ia_cafa"] for ns in report["per_ns"]},
    }, indent=2), flush=True)
    print(f"[iter6] wrote {OUT / 'iter6_result.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
