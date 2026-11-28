"""Per-namespace evaluation. Never max-across-namespaces Fmax (Wave-5 defect #5)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader

from pipeline.config import log
from pipeline.retrieval_baselines import prior_matrix
from pipeline.train import ResidueGODataset, _collate, _fmax


def _aupr_auc_mcc(logits: np.ndarray, Y: sp.csr_matrix) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score, matthews_corrcoef
    Yd = Y.toarray().astype(np.float32)
    P = 1 / (1 + np.exp(-np.clip(logits, -20, 20)))
    # macro over terms with ≥1 positive
    auprs, aucs = [], []
    for j in range(Yd.shape[1]):
        y = Yd[:, j]
        if y.sum() < 1 or y.sum() == len(y):
            continue
        try:
            auprs.append(average_precision_score(y, P[:, j]))
            aucs.append(roc_auc_score(y, P[:, j]))
        except ValueError:
            continue
    # MCC at Fmax threshold approx 0.5
    pred = (P >= 0.5).ravel()
    mcc = float(matthews_corrcoef(Yd.ravel(), pred)) if Yd.size else 0.0
    return {
        "aupr": float(np.mean(auprs)) if auprs else 0.0,
        "auc": float(np.mean(aucs)) if aucs else 0.0,
        "mcc": mcc,
    }


def _smin(logits: np.ndarray, Y: sp.csr_matrix, ia: np.ndarray) -> float:
    """Information-theoretic Smin (lower better). Uses per-term IA weights."""
    Yd = Y.toarray().astype(np.float32)
    P = 1 / (1 + np.exp(-np.clip(logits, -20, 20)))
    ia = np.asarray(ia, dtype=np.float32)
    best = float("inf")
    for thr in np.linspace(0.01, 0.99, 50):
        pred = (P >= thr).astype(np.float32)
        ru = ((Yd * (1 - pred)) * ia[None]).sum(1)  # remaining uncertainty
        mi = (((1 - Yd) * pred) * ia[None]).sum(1)  # misinformation
        s = float(np.mean(np.sqrt(ru ** 2 + mi ** 2)))
        best = min(best, s)
    return best if best < float("inf") else 0.0


def _ia_fmax(
    logits: np.ndarray,
    Y: sp.csr_matrix,
    ia: np.ndarray,
    *,
    child_to_parents=None,
    use_cafa: bool = True,
) -> float:
    """IA-weighted Fmax. Default = cafaeval-faithful (prop=max) to match HiGO bars."""
    P = 1 / (1 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -20, 20)))
    if use_cafa:
        from pipeline.cafaeval_scorer import ia_fmax_cafa
        return float(
            ia_fmax_cafa(
                P, Y, ia, child_to_parents=child_to_parents, propagate=child_to_parents is not None
            )["ia_fmax"]
        )
    # Legacy coarse grid (diagnostics only)
    Yd = Y.toarray().astype(np.float32)
    ia = np.asarray(ia, dtype=np.float32)
    best = 0.0
    w_true = (Yd * ia[None]).sum(1)
    mask = w_true > 0
    if not mask.any():
        return 0.0
    for thr in np.linspace(0.01, 0.99, 50):
        pred = (P >= thr).astype(np.float32)
        tp = (pred * Yd * ia[None]).sum(1)
        pr = (pred * ia[None]).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(pr > 0, tp / pr, 0.0)
            rec = np.where(w_true > 0, tp / w_true, 0.0)
        p, r = prec[mask].mean(), rec[mask].mean()
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        best = max(best, float(f))
    return best


@torch.inference_mode()
def _score_split(hpsa, mean_pool, loader, dev, plm_dim):
    hpsa.eval()
    mean_pool.eval()
    Lh, Lm, Pk, Ys = [], [], [], []
    for residue, mask, y, ipr, taxon, p_knn, max_id, has_hit, pooled in loader:
        logits, _ = hpsa(
            residue.to(dev), mask.to(dev), taxon=taxon.to(dev), interpro=ipr.to(dev),
            p_knn=p_knn.to(dev), max_id=max_id.to(dev), has_hit=has_hit.to(dev),
        )
        Lh.append(logits.float().cpu().numpy())
        Lm.append(mean_pool(pooled.to(dev)).float().cpu().numpy())
        Pk.append(p_knn.numpy())
        Ys.append(y.numpy())
    return (
        np.concatenate(Lh, 0),
        np.concatenate(Lm, 0),
        np.concatenate(Pk, 0),
        sp.vstack([sp.csr_matrix(y) for y in Ys]),
    )


def run_evaluation(cfg, bundle, hb, model_bundle, train_result, *, device, embed_root, split_name="val") -> dict:
    """Score HPSA, mean_pool, knn_transfer per namespace. Report separately — never max-across-ns."""
    from pipeline.feature_extraction import load_pooled

    residue_dim = int(model_bundle["residue_dim"])
    pooled_dim = int(model_bundle["pooled_dim"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    max_len = int(cfg["encoder"].get("window", 1022))
    pooled, ids = load_pooled(embed_root, split_name)
    split = getattr(bundle, split_name)
    assert ids == list(split.ids)

    out = {"split": split_name, "per_ns": {}, "note": "Fmax reported PER namespace; never max-across-ns"}
    bs = min(int(cfg["train"].get("batch_size", 8)), int(cfg["train"].get("residue_batch_size", 4)))

    for ns in cfg.get("eval", {}).get("namespaces", ["MFO", "BPO", "CCO"]):
        if ns not in model_bundle["hpsa"]:
            continue
        ckpt_path = Path(cfg["train"]["output_dir"]) / ns / "best.pt"
        hpsa = model_bundle["hpsa"][ns].to(dev)
        mean_pool = model_bundle["mean_pool"][ns].to(dev)
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=dev, weights_only=False)
            hpsa.load_state_dict(state["hpsa"])
            if "mean_pool" in state:
                mean_pool.load_state_dict(state["mean_pool"])
            else:
                print(f"[evaluate] {ns}: ckpt has no mean_pool (live LoRA) — baseline unscored from ckpt")
            print(f"[evaluate] {ns}: loaded {ckpt_path} (epoch={state.get('epoch')})")

        ds = ResidueGODataset(split_name, bundle, embed_root, hb, ns, max_len=max_len, pooled=pooled)
        loader = DataLoader(
            ds, batch_size=bs, shuffle=False, num_workers=0,
            collate_fn=lambda b: _collate(b, residue_dim, pooled_dim, True),
        )
        Lh, Lm, Pk, Y = _score_split(hpsa, mean_pool, loader, dev, residue_dim)
        ia = np.array([bundle.ia.get(t, 0.0) for t in bundle.vocab[ns]], np.float32)
        if float(ia.max()) <= 0:
            ia = np.ones_like(ia)

        knn_logits = np.log(np.clip(Pk, 1e-6, 1 - 1e-6) / np.clip(1 - Pk, 1e-6, 1 - 1e-6))
        # TRIV-3 frequency baseline
        triv = model_bundle.get("triv3", {}).get(ns)
        if triv is not None:
            Lt = triv(len(ds)).numpy()
        else:
            Lt = np.zeros_like(Lh)

        # Score-level fusion: InterLabelGO+ primary (MATH framing); hard-bin ablation
        from pipeline.blend import (
            blend_identity_vector,
            hard_identity_bin_blend,
            interlabelgo_dynamic_blend,
            rare_blind_prefer_blend,
        )
        from pipeline.cafaeval_scorer import build_parent_index
        from pipeline.triangulation import term_rarity_masks
        bins = [hb.identity_bin.get(pid, "no_hit") for pid in split.ids]
        id_mode = str(cfg.get("model", {}).get("interlabel_id_mode", "mean_top5"))
        id_topk = int(cfg.get("model", {}).get("interlabel_id_topk", 5))
        max_ids = blend_identity_vector(split.ids, hb, mode=id_mode, top_k=id_topk)
        Ph = 1 / (1 + np.exp(-np.clip(Lh, -20, 20)))
        fusion = str(cfg.get("model", {}).get("fusion", "interlabelgo_dynamic"))
        alpha = float(cfg.get("model", {}).get("interlabel_alpha", 0.33))
        kk = float(cfg.get("model", {}).get("interlabel_k", 3.0))
        hi_floor = cfg.get("model", {}).get("interlabel_hi_id_floor", None)
        hi_thr = float(cfg.get("model", {}).get("interlabel_hi_id_thr", 0.95))
        if hi_floor is not None:
            hi_floor = float(hi_floor)
        P_il = interlabelgo_dynamic_blend(
            Pk, Ph, max_ids, alpha=alpha, k=kk, hi_id_thr=hi_thr, hi_id_floor=hi_floor,
        )
        P_hard = hard_identity_bin_blend(Pk, Ph, bins)
        if fusion == "hard_identity_bin_blend":
            Pblend = P_hard
        elif fusion == "rare_blind_prefer":
            rarity = term_rarity_masks(bundle.labels(bundle.train, ns))
            Pblend = rare_blind_prefer_blend(
                Pk, Ph, bins, rarity["rare"],
                base="interlabel", max_pidents=max_ids,
                alpha=alpha, k=kk, hi_id_thr=hi_thr, hi_id_floor=hi_floor,
                blind_mode=str(cfg.get("model", {}).get("rare_blind_mode", "neural")),
                rare_mode=str(cfg.get("model", {}).get("rare_blind_rare_mode", "max_on_blind")),
            )
        else:
            Pblend = P_il  # default: InterLabelGO+ named substitute
        Lb = np.log(np.clip(Pblend, 1e-6, 1 - 1e-6) / np.clip(1 - Pblend, 1e-6, 1 - 1e-6))
        Lil = np.log(np.clip(P_il, 1e-6, 1 - 1e-6) / np.clip(1 - P_il, 1e-6, 1 - 1e-6))
        Lhard = np.log(np.clip(P_hard, 1e-6, 1 - 1e-6) / np.clip(1 - P_hard, 1e-6, 1 - 1e-6))

        parents = (getattr(bundle, "meta", None) or {}).get("term_parents") or {}
        c2p = build_parent_index(bundle.vocab[ns], parents)

        def _pack(logits):
            return {
                "fmax": _fmax(logits, Y),
                "ia_fmax": _ia_fmax(logits, Y, ia, child_to_parents=c2p, use_cafa=True),
                "smin": _smin(logits, Y, ia),
                **_aupr_auc_mcc(logits, Y),
            }

        metrics = {
            "hpsa": _pack(Lh),
            "mean_pool": _pack(Lm),
            "triv3": _pack(Lt),
            "knn_transfer": _pack(knn_logits),
            "interlabelgo_dynamic": _pack(Lil),
            "hard_identity_bin_blend": _pack(Lhard),
            "primary_fusion": fusion,
            "primary_blend": _pack(Lb),
            "n": len(ds),
            "n_terms": len(bundle.vocab[ns]),
        }
        # Kill tests (plan Phase B) — primary blend must beat both arms
        metrics["keep_hpsa"] = metrics["hpsa"]["ia_fmax"] >= metrics["knn_transfer"]["ia_fmax"]
        metrics["keep_blend"] = metrics["primary_blend"]["ia_fmax"] >= max(
            metrics["hpsa"]["ia_fmax"], metrics["knn_transfer"]["ia_fmax"]
        )
        metrics["interlabel_beats_hard"] = (
            metrics["interlabelgo_dynamic"]["ia_fmax"]
            >= metrics["hard_identity_bin_blend"]["ia_fmax"]
        )

        # Multi-scale triangulation (goal.md + RESEARCHER_NOVELTY_TRIANGULATION)
        from pipeline.triangulation import (
            pattern_flags,
            print_tri_summary,
            term_rarity_masks,
            triangulate_arm,
        )
        Y_train = bundle.labels(bundle.train, ns)
        rarity = term_rarity_masks(Y_train)
        tri = {}
        for arm_name, arm_L in (
            ("primary", Lb),
            ("knn", knn_logits),
            ("hpsa", Lh),
            ("interlabelgo", Lil),
            ("hard_bin", Lhard),
            ("mean_pool", Lm),
            ("triv3", Lt),
        ):
            tri[arm_name] = triangulate_arm(
                arm_name, arm_L, Y, ia,
                identity_bins=bins, ids=list(split.ids), rarity=rarity,
            )
            if arm_name in ("primary", "knn"):
                print_tri_summary(ns, arm_name, tri[arm_name])
        flags = pattern_flags(tri["primary"], tri["knn"], tri["hard_bin"])
        metrics["triangulation"] = {"arms": {k: {"global": v["global"],
                                                 "by_identity": v["by_identity"],
                                                 "by_term_rarity": v["by_term_rarity"],
                                                 "by_curation_proxy": v["by_curation_proxy"]}
                                             for k, v in tri.items()},
                                    "pattern_flags": flags}
        print(f"[triangulation] {ns} pattern_flags={flags}", flush=True)

        out["per_ns"][ns] = metrics
        print(
            f"[evaluate] {split_name}/{ns}: "
            f"HPSA F={metrics['hpsa']['fmax']:.4f} IA={metrics['hpsa']['ia_fmax']:.4f} | "
            f"knn IA={metrics['knn_transfer']['ia_fmax']:.4f} | "
            f"InterLabelGO+ IA={metrics['interlabelgo_dynamic']['ia_fmax']:.4f} | "
            f"hard_bin IA={metrics['hard_identity_bin_blend']['ia_fmax']:.4f} | "
            f"primary={fusion} IA={metrics['primary_blend']['ia_fmax']:.4f} "
            f"(keep_blend={metrics['keep_blend']} IL>hard={metrics['interlabel_beats_hard']}) | "
            f"mean_pool F={metrics['mean_pool']['fmax']:.4f} triv3 F={metrics['triv3']['fmax']:.4f}",
            flush=True,
        )

    fvals = [out["per_ns"][ns]["hpsa"]["fmax"] for ns in out["per_ns"]]
    out["fw_mean"] = float(np.mean(fvals)) if fvals else 0.0
    # Goal.md global IA mean over namespaces for primary blend
    ia_prim = [
        out["per_ns"][ns]["primary_blend"]["ia_fmax"]
        for ns in out["per_ns"]
        if "primary_blend" in out["per_ns"][ns]
    ]
    out["ia_fw_mean_primary"] = float(np.mean(ia_prim)) if ia_prim else None
    print(f"[evaluate] Fw_mean (avg per-ns HPSA Fmax)={out['fw_mean']:.4f}")
    if out["ia_fw_mean_primary"] is not None:
        print(f"[evaluate] IA-Fw_mean (primary fusion)={out['ia_fw_mean_primary']:.4f} "
              f"| bars: knn_R2=0.7206 HiGO-R2=0.7178 (context; claim_gate decides)", flush=True)

    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eval_{split_name}.json"
    path.write_text(json.dumps(out, indent=2))
    # Dedicated triangulation artifact for the researcher log
    tri_path = out_dir / f"triangulation_{split_name}.json"
    tri_only = {
        "split": split_name,
        "ia_fw_mean_primary": out.get("ia_fw_mean_primary"),
        "per_ns": {ns: out["per_ns"][ns].get("triangulation") for ns in out["per_ns"]},
        "novelty_ref": "research_workspace/design_notes/RESEARCHER_NOVELTY_TRIANGULATION.md",
    }
    tri_path.write_text(json.dumps(tri_only, indent=2))
    log("evaluate", f"wrote {path}")
    log("evaluate", f"wrote {tri_path}")
    return out
