#!/usr/bin/env python3
"""Full-blind sparse route: knn dense + InterLabel mid + (HPSA ⊔ InterPro2GO) blind.

Runs on locked test score_cache; writes claim_gate input + kill report.
Optional --with-rag for LangGraph TF-IDF refine (slower; smoke showed ≈HPSA).

Usage:
  python scripts/eval_sparse_route_full.py
  python scripts/eval_sparse_route_full.py --with-rag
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

from pipeline.blend import blend_identity_vector, interlabelgo_dynamic_blend
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology
from pipeline.rag_langgraph import (
    build_rag_score_matrix,
    fuse_neural_ipr,
    interpro2go_prior_matrix,
    load_interpro2go,
)
from pipeline.sparse_router import homology_gated_route, kill_criteria_report, route_mask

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
GOGPT_BAR = 0.6866  # GO-GPT published Fmax-ish bar used in claim_gate notes


def _densify_Y(Y) -> np.ndarray:
    if hasattr(Y, "toarray"):
        return Y.toarray().astype(np.float32)
    return np.asarray(Y, dtype=np.float32)


def _ia_fast(P, Yd, ia) -> float:
    """Yd must already be dense float32/float64 (N×T)."""
    ia = np.asarray(ia, dtype=np.float32)
    P = np.asarray(P, dtype=np.float32)
    Yd = np.asarray(Yd, dtype=np.float32)
    w_true = (Yd * ia[None]).sum(1)
    mask = w_true > 0
    if not mask.any():
        return 0.0
    best = 0.0
    # 20 thresholds — enough for routing compare; cafaeval later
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


def _sub(P, Yd, ia, mask) -> float:
    if not np.any(mask):
        return float("nan")
    return _ia_fast(P[mask], Yd[mask], ia)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rag", action="store_true", help="also run LangGraph TF-IDF RAG")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dump = pickle.load(open(PKL, "rb"))
    win = json.loads(WIN.read_text()) if WIN.exists() else {}
    alpha = float(win.get("alpha", 0.25))
    k = float(win.get("k", 4.0))
    floor = win.get("hi_id_floor", 0.15)
    if floor is not None:
        floor = float(floor)

    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)
    test = dump["test"]
    ids = list(test["ids"])
    bins = list(test["bins"])
    assert ids == list(bundle.test.ids)
    masks = route_mask(bins)
    blind, dense = masks["blind"], masks["dense"]
    ids_vec = blend_identity_vector(ids, hb)
    ipr2go = load_interpro2go()
    names = bundle.meta.get("term_names") or {}
    defs = bundle.meta.get("term_defs") or {}

    report = {
        "n": len(ids),
        "n_blind": int(blind.sum()),
        "n_dense": int(dense.sum()),
        "with_rag": bool(args.with_rag),
        "fusion": {"alpha": alpha, "k": k, "hi_id_floor": floor},
        "bars": {"higo_r2": HIGO, "gogpt": GOGPT_BAR, "internal_knn": 0.6974},
        "per_ns": {},
    }
    # persist routed scores for claim_gate
    routed_dump = {"ids": ids, "bins": bins}

    means = {k: [] for k in (
        "knn", "il", "route_hpsa", "route_ipr_max", "route_rag",
        "blind_knn", "blind_hpsa", "blind_ipr_max", "blind_rag",
        "dense_knn", "dense_ipr",
    )}

    for ns in ("MFO", "BPO", "CCO"):
        d = test[ns]
        Pk, Ph, Y, ia = d["Pk"], d["Ph"], d["Y"], d["ia"]
        vocab = bundle.vocab[ns]
        print(f"[eval_sparse] {ns} densify Y + InterPro2GO prior...", flush=True)
        Yd = _densify_Y(Y)
        P_ipr = interpro2go_prior_matrix(bundle.test.interpro, vocab, ipr2go, conf=0.55)
        P_hpsa_ipr = fuse_neural_ipr(Ph, P_ipr, mode="max")

        rag_meta = {"skipped": not args.with_rag}
        if args.with_rag:
            query_texts = [
                " ".join(bundle.test.interpro[i]) if bundle.test.interpro[i] else f"protein {pid}"
                for i, pid in enumerate(ids)
            ]
            P_rag, rag_meta = build_rag_score_matrix(
                base_P=Ph,
                vocab=vocab,
                protein_ids=ids,
                interpro_lists=bundle.test.interpro,
                query_texts=query_texts,
                names=names,
                defs=defs,
                row_mask=blind,
                strength=0.55,
            )
        else:
            P_rag = Ph

        with redirect_stdout(io.StringIO()):
            P_il = interlabelgo_dynamic_blend(
                Pk, Ph, ids_vec, alpha=alpha, k=k, hi_id_floor=floor,
            )
            P_route_h = homology_gated_route(
                Pk, Ph, bins, S_rag=None, max_pidents=ids_vec,
                alpha=alpha, k=k, hi_id_floor=floor,
            )
            P_route_ipr = homology_gated_route(
                Pk, Ph, bins, S_rag=P_hpsa_ipr, max_pidents=ids_vec,
                alpha=alpha, k=k, hi_id_floor=floor, blind_rag_mix=1.0,
            )
            P_route_rag = homology_gated_route(
                Pk, Ph, bins, S_rag=P_rag, max_pidents=ids_vec,
                alpha=alpha, k=k, hi_id_floor=floor, blind_rag_mix=0.5,
            )

        row = {
            "global": {
                "knn": _ia_fast(Pk, Yd, ia),
                "interlabel": _ia_fast(P_il, Yd, ia),
                "route_hpsa": _ia_fast(P_route_h, Yd, ia),
                "route_ipr_max": _ia_fast(P_route_ipr, Yd, ia),
                "route_rag": _ia_fast(P_route_rag, Yd, ia),
            },
            "blind": {
                "knn": _sub(Pk, Yd, ia, blind),
                "hpsa": _sub(Ph, Yd, ia, blind),
                "ipr_max": _sub(P_route_ipr, Yd, ia, blind),
                "rag": _sub(P_route_rag, Yd, ia, blind),
            },
            "dense": {
                "knn": _sub(Pk, Yd, ia, dense),
                "route_ipr_max": _sub(P_route_ipr, Yd, ia, dense),
            },
            "rag_meta": rag_meta,
            "ipr_nnz_frac": float((P_ipr > 0).any(axis=1).mean()),
        }
        report["per_ns"][ns] = row
        routed_dump[ns] = {
            "P_route_ipr_max": P_route_ipr.astype(np.float32),
            "P_route_rag": P_route_rag.astype(np.float32),
            "Y": Y,
            "ia": ia,
            "c2p": d["c2p"],
            "Pk": Pk,
            "Ph": Ph,
        }
        del Yd  # free BPO-sized dense label matrix
        print(
            f"[eval_sparse] {ns} global knn={row['global']['knn']:.4f} "
            f"IL={row['global']['interlabel']:.4f} "
            f"route_ipr={row['global']['route_ipr_max']:.4f} "
            f"route_rag={row['global']['route_rag']:.4f} | "
            f"blind knn={row['blind']['knn']:.4f} hpsa={row['blind']['hpsa']:.4f} "
            f"ipr={row['blind']['ipr_max']:.4f} rag={row['blind']['rag']:.4f}",
            flush=True,
        )
        means["knn"].append(row["global"]["knn"])
        means["il"].append(row["global"]["interlabel"])
        means["route_hpsa"].append(row["global"]["route_hpsa"])
        means["route_ipr_max"].append(row["global"]["route_ipr_max"])
        means["route_rag"].append(row["global"]["route_rag"])
        means["blind_knn"].append(row["blind"]["knn"])
        means["blind_hpsa"].append(row["blind"]["hpsa"])
        means["blind_ipr_max"].append(row["blind"]["ipr_max"])
        means["blind_rag"].append(row["blind"]["rag"])
        means["dense_knn"].append(row["dense"]["knn"])
        means["dense_ipr"].append(row["dense"]["route_ipr_max"])

    m = {k: float(np.nanmean(v)) for k, v in means.items()}
    kill = kill_criteria_report(
        ia_dense_knn=m["dense_knn"],
        ia_dense_routed=m["dense_ipr"],
        ia_blind_knn=m["blind_knn"],
        ia_blind_routed=m["blind_ipr_max"],
    )
    # pick best global arm for claim
    best_name = max(
        ("il", "route_hpsa", "route_ipr_max", "route_rag"),
        key=lambda x: m[x if x != "il" else "il"],
    )
    # fix key
    cand = {
        "interlabel": m["il"],
        "route_hpsa": m["route_hpsa"],
        "route_ipr_max": m["route_ipr_max"],
        "route_rag": m["route_rag"],
    }
    best_name = max(cand, key=cand.get)
    best_ia = cand[best_name]
    report["summary"] = {
        **{f"ia_fw_mean_{k}": v for k, v in m.items()},
        "best_arm": best_name,
        "best_ia_fw_mean": best_ia,
        "vs_higo_r2": best_ia - HIGO,
        "vs_gogpt": best_ia - GOGPT_BAR,
        "kill_ipr_max": kill,
        "sota_claim_allowed_fast_metric": bool(best_ia > HIGO and kill["ge80_ok"]),
        "note": "Fast IA grid (not cafaeval). claim_gate cafaeval required before package.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sparse_route_full.json").write_text(json.dumps(report, indent=2))
    npz_path = OUT / "routed_scores.npz"
    # save only route_ipr_max probs for claim_gate (lighter than full pickle)
    save = {"ids": np.array(ids), "bins": np.array(bins)}
    for ns in ("MFO", "BPO", "CCO"):
        save[f"{ns}_P"] = routed_dump[ns]["P_route_ipr_max"]
        save[f"{ns}_ia"] = routed_dump[ns]["ia"]
    np.savez_compressed(npz_path, **save)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"[eval_sparse] wrote {OUT / 'sparse_route_full.json'}", flush=True)
    print(f"[eval_sparse] wrote {npz_path}", flush=True)

    # lightweight claim snapshot
    claim = {
        "primary_ia_fw_mean": best_ia,
        "arm": best_name,
        "higo_r2_bar": HIGO,
        "gogpt_bar": GOGPT_BAR,
        "beats_higo_fast": best_ia > HIGO,
        "beats_gogpt_fast": best_ia > GOGPT_BAR,
        "kill": kill,
        "sota_claim_allowed": False,  # require cafaeval claim_gate
        "reason": "fast IA only — run claim_gate cafaeval before claiming",
    }
    (OUT / "CLAIM_SNAPSHOT.json").write_text(json.dumps(claim, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
