#!/usr/bin/env python3
"""Multi-metric triangulation board on locked test (goal.md suite).

Arms: knn | HPSA | InterLabelGO+ | iter6 LTR (dense-gated knn/HPSA/IPR2GO)
Metrics: Fmax, IA-Fw (fast + cafaeval summary), Smin, AUPR/AUC (term subsample), MCC

Usage:
  python scripts/multi_metric_board.py
  python scripts/multi_metric_board.py --aupr-terms 0   # skip AUPR/AUC
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.blend import blend_identity_vector, interlabelgo_dynamic_blend
from pipeline.cafaeval_scorer import ia_fmax_cafa
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.evaluate import _aupr_auc_mcc, _smin
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology
from pipeline.rag_langgraph import interpro2go_prior_matrix, load_interpro2go
from pipeline.sparse_router import DENSE_BINS
from pipeline.train import _fmax

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_metric_board"
)
PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/score_cache.pkl"
)
WIN = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/winning_fusion.json"
)
ITER6 = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter6_ltr/iter6_result.json"
)
BARS = {
    "higo_r2_ia_fw": 0.7178,
    "gogpt_ia_fw": 0.6866,
    "internal_knn_ia_fw": 0.6974,
    "higo_r2_knn_pfa_tv2": 0.7206,
    "note": "External bars are protocol-tagged; only same-scorer rows are apples-to-apples.",
}


def _logits_from_P(P: np.ndarray) -> np.ndarray:
    eps = 1e-6
    P = np.clip(np.asarray(P, dtype=np.float64), eps, 1 - eps)
    return np.log(P / (1 - P))


def _ia_fast(P, Y, ia) -> float:
    Yd = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    Yd = np.asarray(Yd, dtype=np.float32)
    ia = np.asarray(ia, dtype=np.float32)
    P = np.asarray(P, dtype=np.float32)
    w_true = (Yd * ia[None]).sum(1)
    mask = w_true > 0
    if not mask.any():
        return 0.0
    best = 0.0
    for thr in np.linspace(0.01, 0.99, 40):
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


def _aupr_auc_sample(P, Y, *, n_terms: int, seed: int = 42) -> dict:
    """Macro AUPR/AUC on a reproducible subsample of eligible terms (speed)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    Yd = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    Yd = np.asarray(Yd, dtype=np.float32)
    P = np.asarray(P, dtype=np.float32)
    eligible = [j for j in range(Yd.shape[1]) if 0 < Yd[:, j].sum() < Yd.shape[0]]
    if not eligible:
        return {"aupr": 0.0, "auc": 0.0, "n_terms_scored": 0, "n_terms_eligible": 0}
    rng = np.random.default_rng(seed)
    if n_terms > 0 and len(eligible) > n_terms:
        pick = rng.choice(eligible, size=n_terms, replace=False)
    else:
        pick = np.asarray(eligible)
    auprs, aucs = [], []
    for j in pick:
        y = Yd[:, j]
        try:
            auprs.append(average_precision_score(y, P[:, j]))
            aucs.append(roc_auc_score(y, P[:, j]))
        except ValueError:
            continue
    return {
        "aupr": float(np.mean(auprs)) if auprs else 0.0,
        "auc": float(np.mean(aucs)) if aucs else 0.0,
        "n_terms_scored": len(auprs),
        "n_terms_eligible": len(eligible),
        "subsample": int(n_terms),
    }


def _mcc_at_half(P, Y) -> float:
    from sklearn.metrics import matthews_corrcoef

    Yd = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    pred = (np.asarray(P) >= 0.5).ravel()
    return float(matthews_corrcoef(np.asarray(Yd).ravel(), pred)) if Yd.size else 0.0


def _pack(P, Y, ia, c2p, *, aupr_terms: int, do_cafa: bool) -> dict:
    logits = _logits_from_P(P)
    row = {
        "fmax": _fmax(logits, Y),
        "ia_fmax_fast": _ia_fast(P, Y, ia),
        "smin": _smin(logits, Y, ia),
        "mcc@0.5": _mcc_at_half(P, Y),
        "n": int(Y.shape[0]),
    }
    if aupr_terms != 0:
        row.update(_aupr_auc_sample(P, Y, n_terms=max(aupr_terms, 0)))
    if do_cafa:
        row["ia_fmax_cafa"] = float(
            ia_fmax_cafa(P, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"]
        )
    return row


def _gated_mix(Pk, Ph, Pi, w, dense_mask):
    out = (w[0] * Pk + w[1] * Ph + w[2] * Pi).astype(np.float32)
    if dense_mask.any():
        out[dense_mask] = Pk[dense_mask]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aupr-terms", type=int, default=400, help="0=skip AUPR/AUC")
    ap.add_argument("--cafa", action="store_true", help="also cafaeval IA (slow)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    dump = pickle.load(open(PKL, "rb"))
    win = json.loads(WIN.read_text())
    iter6 = json.loads(ITER6.read_text()) if ITER6.exists() else {"per_ns": {}}
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)
    ipr2go = load_interpro2go()

    test = dump["test"]
    ids = list(test["ids"])
    bins = list(test["bins"])
    assert ids == list(bundle.test.ids)
    dense = np.isin(np.asarray(bins), list(DENSE_BINS))
    ids_vec = blend_identity_vector(ids, hb)
    alpha = float(win.get("interlabel_alpha", 0.25))
    k = float(win.get("interlabel_k", 4.0))
    floor = float(win.get("interlabel_hi_id_floor", 0.15))

    board = {
        "split": "test",
        "n": len(ids),
        "bars": BARS,
        "aupr_terms": args.aupr_terms,
        "cafa": bool(args.cafa),
        "per_ns": {},
        "summary": {},
    }
    arm_means = {
        "knn": [], "hpsa": [], "interlabel": [], "iter6_ltr": [],
    }

    for ns in ("MFO", "BPO", "CCO"):
        print(f"[metric_board] {ns}...", flush=True)
        d = test[ns]
        Pk, Ph, Y, ia, c2p = d["Pk"], d["Ph"], d["Y"], d["ia"], d["c2p"]
        with redirect_stdout(io.StringIO()):
            P_il = interlabelgo_dynamic_blend(
                Pk, Ph, ids_vec, alpha=alpha, k=k, hi_id_floor=floor,
            )
        Pi = interpro2go_prior_matrix(bundle.test.interpro, bundle.vocab[ns], ipr2go, conf=0.55)
        wrow = iter6.get("per_ns", {}).get(ns, {})
        w = (
            float(wrow.get("w_knn", 0.5)),
            float(wrow.get("w_hpsa", 0.5)),
            float(wrow.get("w_ipr", 0.0)),
        )
        P_ltr = _gated_mix(Pk, Ph, Pi, w, dense)

        arms = {
            "knn": Pk,
            "hpsa": Ph,
            "interlabel": P_il,
            "iter6_ltr": P_ltr,
        }
        ns_out = {"weights_iter6": {"w_knn": w[0], "w_hpsa": w[1], "w_ipr": w[2]}, "arms": {}}
        for name, P in arms.items():
            print(f"[metric_board]   {ns}/{name} metrics...", flush=True)
            row = _pack(P, Y, ia, c2p, aupr_terms=args.aupr_terms, do_cafa=args.cafa)
            ns_out["arms"][name] = row
            arm_means[name].append(row.get("ia_fmax_cafa", row["ia_fmax_fast"]))
            print(
                f"[metric_board]   {ns}/{name}: Fmax={row['fmax']:.4f} "
                f"IA_fast={row['ia_fmax_fast']:.4f} Smin={row['smin']:.4f} "
                f"AUPR={row.get('aupr', float('nan')):.4f} MCC={row['mcc@0.5']:.4f}",
                flush=True,
            )
        board["per_ns"][ns] = ns_out

    board["summary"] = {
        arm: {
            "ia_fw_mean": float(np.mean(vs)),
            "vs_higo_r2": float(np.mean(vs)) - BARS["higo_r2_ia_fw"],
            "vs_gogpt": float(np.mean(vs)) - BARS["gogpt_ia_fw"],
        }
        for arm, vs in arm_means.items()
    }
    path = OUT / "metric_board.json"
    path.write_text(json.dumps(board, indent=2))
    # markdown table
    lines = [
        "# Multi-metric board (locked test)",
        "",
        "| Arm | IA-Fw mean | vs HiGO | vs GO-GPT |",
        "|---|---|---|---|",
    ]
    for arm, s in board["summary"].items():
        lines.append(
            f"| {arm} | {s['ia_fw_mean']:.4f} | {s['vs_higo_r2']:+.4f} | {s['vs_gogpt']:+.4f} |"
        )
    lines += [
        "",
        "Per-NS Fmax / Smin / AUPR / MCC in `metric_board.json`.",
        f"AUPR subsample terms={args.aupr_terms} (0=skipped). cafaeval={args.cafa}.",
        "",
        "## External bars (protocol-tagged, not same-split)",
        "- HiGO-R2 IA-Fw 0.7178 | GO-GPT 0.6866 | internal knn 0.6974 | PFA knn TV2 0.7206",
        "- CAFA5 Kaggle wFmax ~0.58 (ProtBoost) — different protocol",
    ]
    (OUT / "METRIC_BOARD.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(board["summary"], indent=2), flush=True)
    print(f"[metric_board] wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
