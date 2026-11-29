#!/usr/bin/env python3
"""HiGO-R2 dense floor: knn_sharp scored GLOBAL + per identity bin on locked test.

Writes phase1_goalpha_split_lock/knn_dense_floor.json with ge80 vs no_hit/<30 tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import build_sharpened_homology, prior_matrix
from pipeline.train import _fmax
from pipeline.evaluate import _ia_fmax

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_split_lock"
)
BLIND = {"no_hit", "<30"}
DENSE_HI = {"100", "95-99.9", "80-95"}  # ~ge80 family


def _pack(logits, Y, ia):
    # Fmax + IA only — skip per-term AUPR/AUC (O(n·T) sklearn) on bin tables
    row = {
        "fmax": _fmax(logits, Y),
        "ia_fmax": _ia_fmax(logits, Y, ia, use_cafa=False),
        "n": int(Y.shape[0]),
    }
    return row


def main() -> int:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario=scenario)
    OUT.mkdir(parents=True, exist_ok=True)
    print("[knn_dense_floor] loading bundle + knn_sharp...", flush=True)
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    test = bundle.test
    bins = [knn["identity_bin"].get(pid, "no_hit") for pid in test.ids]
    bins_arr = np.asarray(bins)

    report = {
        "step": 1,
        "name": "higo_dense_floor",
        "knn_meta": knn.get("meta"),
        "test_n": len(test.ids),
        "bin_counts": {b: int((bins_arr == b).sum()) for b in sorted(set(bins))},
        "per_ns": {},
        "summary": {},
    }

    for ns in cfg["eval"]["namespaces"]:
        if not bundle.vocab.get(ns):
            continue
        P = prior_matrix(test, knn, ns).toarray().astype(np.float64)
        eps = 1e-6
        logits = np.log(np.clip(P, eps, 1 - eps) / np.clip(1 - P, eps, 1 - eps))
        Y = bundle.labels(test, ns)
        if sp.issparse(Y):
            Y = Y.tocsr()
        ia = np.array([bundle.ia.get(t, 0.0) for t in bundle.vocab[ns]], np.float32)
        if float(ia.max()) <= 0:
            ia = np.ones_like(ia)

        ns_out = {"global": _pack(logits, Y, ia), "by_bin": {}}
        print(
            f"[knn_dense_floor] {ns} GLOBAL n={Y.shape[0]} "
            f"Fmax={ns_out['global']['fmax']:.4f} IA={ns_out['global']['ia_fmax']:.4f}",
            flush=True,
        )

        for b in sorted(set(bins)):
            mask = bins_arr == b
            if not mask.any():
                continue
            Yb = Y[mask]
            row = _pack(logits[mask], Yb, ia)
            ns_out["by_bin"][b] = row
            print(
                f"[knn_dense_floor] {ns} bin={b:8s} n={row['n']:5d} "
                f"Fmax={row['fmax']:.4f} IA={row['ia_fmax']:.4f}",
                flush=True,
            )

        # aggregates
        blind_mask = np.isin(bins_arr, list(BLIND))
        dense_mask = np.isin(bins_arr, list(DENSE_HI))
        if blind_mask.any():
            ns_out["blind_no_hit_lt30"] = _pack(logits[blind_mask], Y[blind_mask], ia)
        if dense_mask.any():
            ns_out["dense_ge80_family"] = _pack(logits[dense_mask], Y[dense_mask], ia)
        report["per_ns"][ns] = ns_out

    # mean IA across NS
    def mean_ia(key):
        vals = []
        for ns, d in report["per_ns"].items():
            if key == "global":
                vals.append(d["global"]["ia_fmax"])
            elif key in d:
                vals.append(d[key]["ia_fmax"])
        return float(np.mean(vals)) if vals else None

    report["summary"] = {
        "ia_fw_mean_global": mean_ia("global"),
        "ia_fw_mean_blind": mean_ia("blind_no_hit_lt30"),
        "ia_fw_mean_dense_ge80_family": mean_ia("dense_ge80_family"),
        "higo_r2_bar": 0.7178,
        "internal_knn_bar": 0.6974,
        "note": "Dense ge80 family is where HiGO-R2 must stay strong; blind is the engineering target.",
    }
    path = OUT / "knn_dense_floor.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"[knn_dense_floor] wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
