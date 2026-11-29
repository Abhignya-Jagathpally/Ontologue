#!/usr/bin/env python3
"""Small-sample / full ablation: sparse router ± LangGraph RAG on locked test.

Uses iter1 score_cache (Pk=knn, Ph=HPSA). RAG only on BLIND bins.
Pre-registered: blind IA-Fw δ ≥ +0.05 vs knn; ge80 drop ≤ 0.005 vs knn.

Usage:
  python scripts/smoke_sparse_rag.py            # full test blind
  python scripts/smoke_sparse_rag.py --max-blind 64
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.blend import BLIND_BINS, interlabelgo_dynamic_blend  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.data_loading import build_data_bundle  # noqa: E402
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology  # noqa: E402
from pipeline.blend import blend_identity_vector  # noqa: E402
from pipeline.rag_langgraph import build_rag_score_matrix  # noqa: E402
from pipeline.sparse_router import (  # noqa: E402
    homology_gated_route,
    kill_criteria_report,
    route_mask,
)

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_sparse_rag"
)
PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/score_cache.pkl"
)
WIN = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/winning_fusion.json"
)
HIGO = 0.7178


def _ia_fast(P, Y, ia) -> float:
    """IA-weighted Fmax, 40-thr grid (iter5 smoke path — cafaeval later at claim_gate)."""
    Yd = np.asarray(Y.toarray() if hasattr(Y, "toarray") else Y, dtype=np.float64)
    ia = np.asarray(ia, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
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


def _ia(P, Y, ia, c2p=None) -> float:
    return _ia_fast(P, Y, ia)


def _subset_ia(P, Y, ia, c2p, mask) -> float:
    if not mask.any():
        return float("nan")
    return _ia(P[mask], Y[mask], ia, c2p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-blind", type=int, default=0, help="0=all blind rows")
    ap.add_argument("--rag-strength", type=float, default=0.40)
    ap.add_argument("--blind-rag-mix", type=float, default=0.35)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("[smoke_sparse_rag] loading score_cache + winning fusion...", flush=True)
    dump = pickle.load(open(PKL, "rb"))
    win = json.loads(WIN.read_text()) if WIN.exists() else {}
    alpha = float(win.get("alpha", 0.25))
    k = float(win.get("k", 4.0))
    floor = win.get("hi_id_floor", 0.15)
    if floor is not None:
        floor = float(floor)

    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    print("[smoke_sparse_rag] loading DataBundle for InterPro + term text...", flush=True)
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)

    test = dump["test"]
    ids = list(test["ids"])
    bins = list(test["bins"])
    assert ids == list(bundle.test.ids), "score_cache ids != bundle.test.ids — refuse"

    masks = route_mask(bins)
    blind = masks["blind"]
    dense = masks["dense"]
    print(
        f"[smoke_sparse_rag] n={len(ids)} blind={int(blind.sum())} dense={int(dense.sum())}",
        flush=True,
    )

    # optional subsample for smoke
    if args.max_blind and args.max_blind > 0:
        bi = np.where(blind)[0]
        keep = set(bi[: args.max_blind].tolist())
        # evaluate still on all rows for ge80; RAG only on keep
        rag_mask = np.array([i in keep for i in range(len(ids))], dtype=bool)
        print(f"[smoke_sparse_rag] RAG smoke mask n={int(rag_mask.sum())}", flush=True)
    else:
        rag_mask = blind

    ids_vec = blend_identity_vector(ids, hb)
    names = bundle.meta.get("term_names") or {}
    defs = bundle.meta.get("term_defs") or {}

    report = {
        "step": "sparse_rag_smoke",
        "n": len(ids),
        "n_blind": int(blind.sum()),
        "n_dense": int(dense.sum()),
        "fusion": {"alpha": alpha, "k": k, "hi_id_floor": floor},
        "rag_strength": args.rag_strength,
        "blind_rag_mix": args.blind_rag_mix,
        "higo_r2_bar": HIGO,
        "per_ns": {},
        "summary": {},
    }

    ia_knn_g, ia_il_g, ia_route_g, ia_rag_g = [], [], [], []
    ia_knn_b, ia_rag_b = [], []
    ia_knn_d, ia_rag_d = [], []

    for ns in ("MFO", "BPO", "CCO"):
        d = test[ns]
        Pk, Ph, Y, ia, c2p = d["Pk"], d["Ph"], d["Y"], d["ia"], d["c2p"]
        vocab = bundle.vocab[ns]

        with redirect_stdout(io.StringIO()):
            P_il = interlabelgo_dynamic_blend(
                Pk, Ph, ids_vec, alpha=alpha, k=k, hi_id_floor=floor,
            )

        # RAG matrix from neural base on blind rows
        print(f"[smoke_sparse_rag] RAG refine {ns}...", flush=True)
        query_texts = []
        for i, pid in enumerate(ids):
            # protein-side text: InterPro ids as tokens + empty name (no UniProt abstract yet)
            iprs = bundle.test.interpro[i] if i < len(bundle.test.interpro) else []
            query_texts.append(" ".join(iprs) if iprs else f"protein {pid}")
        P_rag_arm, rag_meta = build_rag_score_matrix(
            base_P=Ph,
            vocab=vocab,
            protein_ids=ids,
            interpro_lists=bundle.test.interpro,
            query_texts=query_texts,
            names=names,
            defs=defs,
            row_mask=rag_mask,
            strength=args.rag_strength,
        )

        with redirect_stdout(io.StringIO()):
            P_route = homology_gated_route(
                Pk, Ph, bins, S_rag=None, max_pidents=ids_vec,
                alpha=alpha, k=k, hi_id_floor=floor,
            )
            P_route_rag = homology_gated_route(
                Pk, Ph, bins, S_rag=P_rag_arm, max_pidents=ids_vec,
                alpha=alpha, k=k, hi_id_floor=floor,
                blind_rag_mix=args.blind_rag_mix,
            )

        row = {
            "global": {
                "knn": _ia(Pk, Y, ia, c2p),
                "hpsa": _ia(Ph, Y, ia, c2p),
                "interlabel": _ia(P_il, Y, ia, c2p),
                "route_no_rag": _ia(P_route, Y, ia, c2p),
                "route_rag": _ia(P_route_rag, Y, ia, c2p),
            },
            "blind": {
                "knn": _subset_ia(Pk, Y, ia, c2p, blind),
                "hpsa": _subset_ia(Ph, Y, ia, c2p, blind),
                "route_no_rag": _subset_ia(P_route, Y, ia, c2p, blind),
                "route_rag": _subset_ia(P_route_rag, Y, ia, c2p, blind),
            },
            "dense_ge80": {
                "knn": _subset_ia(Pk, Y, ia, c2p, dense),
                "route_rag": _subset_ia(P_route_rag, Y, ia, c2p, dense),
            },
            "rag_meta": rag_meta,
        }
        report["per_ns"][ns] = row
        print(
            f"[smoke_sparse_rag] {ns} global knn={row['global']['knn']:.4f} "
            f"IL={row['global']['interlabel']:.4f} route+rag={row['global']['route_rag']:.4f} | "
            f"blind knn={row['blind']['knn']:.4f} hpsa={row['blind']['hpsa']:.4f} "
            f"rag={row['blind']['route_rag']:.4f} | "
            f"dense knn={row['dense_ge80']['knn']:.4f} route={row['dense_ge80']['route_rag']:.4f}",
            flush=True,
        )
        ia_knn_g.append(row["global"]["knn"])
        ia_il_g.append(row["global"]["interlabel"])
        ia_route_g.append(row["global"]["route_no_rag"])
        ia_rag_g.append(row["global"]["route_rag"])
        ia_knn_b.append(row["blind"]["knn"])
        ia_rag_b.append(row["blind"]["route_rag"])
        ia_knn_d.append(row["dense_ge80"]["knn"])
        ia_rag_d.append(row["dense_ge80"]["route_rag"])

    mean = lambda xs: float(np.nanmean(xs))
    kill = kill_criteria_report(
        ia_dense_knn=mean(ia_knn_d),
        ia_dense_routed=mean(ia_rag_d),
        ia_blind_knn=mean(ia_knn_b),
        ia_blind_routed=mean(ia_rag_b),
    )
    report["summary"] = {
        "ia_fw_mean_knn": mean(ia_knn_g),
        "ia_fw_mean_interlabel": mean(ia_il_g),
        "ia_fw_mean_route_no_rag": mean(ia_route_g),
        "ia_fw_mean_route_rag": mean(ia_rag_g),
        "ia_fw_mean_blind_knn": mean(ia_knn_b),
        "ia_fw_mean_blind_rag": mean(ia_rag_b),
        "ia_fw_mean_dense_knn": mean(ia_knn_d),
        "ia_fw_mean_dense_route_rag": mean(ia_rag_d),
        "vs_higo_r2": mean(ia_rag_g) - HIGO,
        "kill": kill,
    }
    path = OUT / "sparse_rag_smoke.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"[smoke_sparse_rag] wrote {path}", flush=True)
    md = OUT / "SPARSE_RAG.md"
    md.write_text(
        "# Sparse homology + LangGraph RAG smoke\n\n"
        f"- Global route+RAG IA-Fw mean: **{report['summary']['ia_fw_mean_route_rag']:.4f}** "
        f"(HiGO-R2 bar {HIGO}, Δ={report['summary']['vs_higo_r2']:+.4f})\n"
        f"- Blind knn→RAG: {report['summary']['ia_fw_mean_blind_knn']:.4f} → "
        f"{report['summary']['ia_fw_mean_blind_rag']:.4f} "
        f"(δ={kill['blind_delta']:+.4f}, prereg≥{kill['prereg_blind_delta']}, "
        f"ok={kill['blind_ok']})\n"
        f"- Dense ge80 knn→route: {report['summary']['ia_fw_mean_dense_knn']:.4f} → "
        f"{report['summary']['ia_fw_mean_dense_route_rag']:.4f} "
        f"(drop={kill['ge80_drop']:+.4f}, eps≤{kill['ge80_eps']}, ok={kill['ge80_ok']})\n"
        f"- Kill pass_both: **{kill['pass_both']}**\n"
    )
    print(f"[smoke_sparse_rag] wrote {md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
