#!/usr/bin/env python3
"""Cafaeval claim_gate on homology-gated routed scores (InterPro2GO blind arm).

Loads score_cache for Y/ia/c2p and routed_scores.npz for P_route_ipr_max.
Writes phase1_goalpha_sparse_rag/claim_gate.json — sota_claim_allowed only if
IA-Fw mean > HiGO-R2 0.7178 and ge80 kill still holds.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.cafaeval_scorer import ia_fmax_cafa
from pipeline.sparse_router import BLIND_IA_DELTA_PREREG, GE80_REGRESSION_EPS, route_mask

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_sparse_rag"
)
PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/score_cache.pkl"
)
NPZ = OUT / "routed_scores.npz"
HIGO = 0.7178
GOGPT = 0.6866
INTERNAL_KNN = 0.6974


def main() -> int:
    if not NPZ.exists():
        print(f"[claim_gate_sparse] missing {NPZ}", flush=True)
        return 2
    dump = pickle.load(open(PKL, "rb"))
    z = np.load(NPZ, allow_pickle=True)
    bins = [str(b) for b in z["bins"].tolist()]
    masks = route_mask(bins)
    blind, dense = masks["blind"], masks["dense"]

    per_ns = {}
    ias_route, ias_knn, ias_il_proxy = [], [], []
    ias_blind_r, ias_blind_k, ias_dense_r, ias_dense_k = [], [], [], []

    for ns in ("MFO", "BPO", "CCO"):
        d = dump["test"][ns]
        P = z[f"{ns}_P"]
        Y, ia, c2p = d["Y"], d["ia"], d["c2p"]
        Pk = d["Pk"]
        print(f"[claim_gate_sparse] cafaeval {ns}...", flush=True)
        r = float(ia_fmax_cafa(P, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])
        k = float(ia_fmax_cafa(Pk, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])
        # subsets
        def sub(scores, mask):
            if not mask.any():
                return float("nan")
            return float(
                ia_fmax_cafa(scores[mask], Y[mask], ia, child_to_parents=c2p, propagate=True)[
                    "ia_fmax"
                ]
            )

        row = {
            "route_ipr_max": r,
            "knn": k,
            "blind_route": sub(P, blind),
            "blind_knn": sub(Pk, blind),
            "dense_route": sub(P, dense),
            "dense_knn": sub(Pk, dense),
        }
        per_ns[ns] = row
        ias_route.append(r)
        ias_knn.append(k)
        ias_blind_r.append(row["blind_route"])
        ias_blind_k.append(row["blind_knn"])
        ias_dense_r.append(row["dense_route"])
        ias_dense_k.append(row["dense_knn"])
        print(
            f"[claim_gate_sparse] {ns} route={r:.4f} knn={k:.4f} "
            f"blind {row['blind_knn']:.4f}→{row['blind_route']:.4f} "
            f"dense {row['dense_knn']:.4f}→{row['dense_route']:.4f}",
            flush=True,
        )

    mean_r = float(np.mean(ias_route))
    mean_k = float(np.mean(ias_knn))
    ge80_drop = float(np.nanmean(ias_dense_k) - np.nanmean(ias_dense_r))
    blind_delta = float(np.nanmean(ias_blind_r) - np.nanmean(ias_blind_k))
    beats_higo = mean_r > HIGO
    beats_gogpt = mean_r > GOGPT
    ge80_ok = ge80_drop <= GE80_REGRESSION_EPS
    blind_ok = blind_delta >= BLIND_IA_DELTA_PREREG
    allowed = bool(beats_higo and beats_gogpt and ge80_ok)

    out = {
        "bars": {
            "higo_r2": HIGO,
            "gogpt_beam": GOGPT,
            "internal_knn_bar": INTERNAL_KNN,
            "higo_r2_knn_pfa_tv2": 0.7206,
        },
        "passed": allowed,
        "sota_claim_allowed": allowed,
        "checks": {
            "claim_ia_fw_mean": mean_r,
            "knn_ia_fw_mean": mean_k,
            "gaps": {
                "vs_higo_r2": mean_r - HIGO,
                "vs_gogpt": mean_r - GOGPT,
                "vs_internal_knn": mean_r - INTERNAL_KNN,
            },
            "per_ns": per_ns,
            "kill": {
                "ge80_drop": ge80_drop,
                "ge80_ok": ge80_ok,
                "blind_delta": blind_delta,
                "blind_ok": blind_ok,
                "pass_both": bool(ge80_ok and blind_ok),
            },
            "arm": "homology_gated_route + InterPro2GO max on blind",
        },
        "note": (
            "Package/release only if sota_claim_allowed. "
            "Multi-seed Holm still required for paper claim."
        ),
    }
    path = OUT / "claim_gate.json"
    path.write_text(json.dumps(out, indent=2))
    (OUT / "CLAIM_STATUS.md").write_text(
        f"# Claim status (sparse route)\n\n"
        f"- IA-Fw mean (cafaeval): **{mean_r:.4f}**\n"
        f"- vs HiGO-R2 {HIGO}: **{mean_r - HIGO:+.4f}**\n"
        f"- vs GO-GPT {GOGPT}: **{mean_r - GOGPT:+.4f}**\n"
        f"- ge80 drop: {ge80_drop:+.4f} (ok={ge80_ok})\n"
        f"- blind δ: {blind_delta:+.4f} (ok={blind_ok})\n"
        f"- **sota_claim_allowed: {allowed}**\n"
    )
    print(json.dumps(out["checks"]["gaps"], indent=2), flush=True)
    print(f"[claim_gate_sparse] sota_claim_allowed={allowed} wrote {path}", flush=True)
    return 0 if True else 1


if __name__ == "__main__":
    raise SystemExit(main())
