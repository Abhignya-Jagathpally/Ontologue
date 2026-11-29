#!/usr/bin/env python3
"""Iter7: LoRA HPSA Ph (iter2/3 embeds) + knn + InterPro2GO scalar LTR (dense-gated).

Reuses phase1_sota_iter3_perns embeds + phase1_sota_iter2_lora HPSA heads.
Val-selects weights; test cafaeval. Target: close remaining ~0.013 to HiGO-R2.
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.cafaeval_scorer import build_parent_index, ia_fmax_cafa
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.feature_extraction import load_pooled
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology, prior_matrix
from pipeline.model import build_model
from pipeline.rag_langgraph import interpro2go_prior_matrix, load_interpro2go
from pipeline.sparse_router import DENSE_BINS
from pipeline.train import ResidueGODataset, _collate

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter7_lora_ltr"
)
LORA_RUN = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter2_lora"
)
EMB_ROOT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter3_perns"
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


@torch.no_grad()
def _score_hpsa(hpsa, loader, device, residue_dim):
    hpsa.eval()
    L = []
    for residue, mask, y, ipr, taxon, p_knn, max_id, has_hit, pooled in loader:
        logits, _ = hpsa(
            residue.to(device), mask.to(device),
            taxon=taxon.to(device), interpro=ipr.to(device),
            p_knn=p_knn.to(device), max_id=max_id.to(device), has_hit=has_hit.to(device),
        )
        L.append(logits.float().cpu().numpy())
    return np.concatenate(L, 0)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[iter7] device={device}", flush=True)
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)
    ipr2go = load_interpro2go()

    meta = json.loads((EMB_ROOT / "embeds_MFO" / "meta.json").read_text()) if (
        EMB_ROOT / "embeds_MFO" / "meta.json"
    ).exists() else {"hidden": 480, "residue_dim": 256}
    pooled_dim = int(meta.get("hidden", 480))
    residue_dim = int(meta.get("residue_dim", 256))
    model_bundle = build_model(cfg, bundle, residue_dim=residue_dim, pooled_dim=pooled_dim)
    window = int(cfg["encoder"].get("window", 1022))
    dev = torch.device(device)

    report = {"iter": 7, "method": "lora_hpsa_Ph + knn + ipr2go LTR dense-gated", "per_ns": {}}
    test_ias = []

    for ns in ("MFO", "BPO", "CCO"):
        emb_root = EMB_ROOT / f"embeds_{ns}"
        hpsa_ckpt = LORA_RUN / ns / "best.pt"
        print(f"[iter7] {ns} load LoRA HPSA {hpsa_ckpt}", flush=True)
        state = torch.load(hpsa_ckpt, map_location="cpu", weights_only=False)
        model_bundle["hpsa"][ns].load_state_dict(state["hpsa"], strict=False)
        hpsa = model_bundle["hpsa"][ns].to(dev)

        Ph_by_split = {}
        for split_name in ("val", "test"):
            pooled, ids = load_pooled(emb_root, split_name)
            split = getattr(bundle, split_name)
            assert list(ids) == list(split.ids), f"{ns}/{split_name} id mismatch"
            ds = ResidueGODataset(
                split_name, bundle, emb_root, hb, ns, max_len=window, pooled=pooled,
            )
            loader = DataLoader(
                ds, batch_size=16, shuffle=False, num_workers=0,
                collate_fn=lambda b: _collate(b, residue_dim, pooled_dim, True),
            )
            Lh = _score_hpsa(hpsa, loader, dev, residue_dim)
            Ph_by_split[split_name] = (1 / (1 + np.exp(-np.clip(Lh, -20, 20)))).astype(np.float32)
            print(f"[iter7] {ns}/{split_name} Ph shape={Ph_by_split[split_name].shape}", flush=True)

        vocab = bundle.vocab[ns]
        # val grid
        Pk_v = prior_matrix(bundle.val, knn, ns).toarray().astype(np.float32)
        Ph_v = Ph_by_split["val"]
        Yd_v = bundle.labels(bundle.val, ns).toarray().astype(np.float32)
        ia = np.array([bundle.ia.get(t, 0.0) for t in vocab], np.float32)
        dense_v = np.isin(
            np.asarray([knn["identity_bin"].get(pid, "no_hit") for pid in bundle.val.ids]),
            list(DENSE_BINS),
        )
        Pi_v = interpro2go_prior_matrix(bundle.val.interpro, vocab, ipr2go, conf=0.55)
        best_w, best_val = (1.0, 0.0, 0.0), -1.0
        for w in _weight_grid(0.25):
            s = _ia_fast(_gated_mix(Pk_v, Ph_v, Pi_v, w, dense_v), Yd_v, ia)
            if s > best_val:
                best_val, best_w = s, w
        print(f"[iter7] {ns} val best w={best_w} IA={best_val:.4f}", flush=True)

        Pk_t = prior_matrix(bundle.test, knn, ns).toarray().astype(np.float32)
        Ph_t = Ph_by_split["test"]
        Y_t = bundle.labels(bundle.test, ns)
        dense_t = np.isin(
            np.asarray([knn["identity_bin"].get(pid, "no_hit") for pid in bundle.test.ids]),
            list(DENSE_BINS),
        )
        Pi_t = interpro2go_prior_matrix(bundle.test.interpro, vocab, ipr2go, conf=0.55)
        P_t = _gated_mix(Pk_t, Ph_t, Pi_t, best_w, dense_t)
        c2p = build_parent_index(vocab, bundle.meta.get("term_parents") or {})
        print(f"[iter7] {ns} cafaeval...", flush=True)
        ia_cafa = float(
            ia_fmax_cafa(P_t, Y_t, ia, child_to_parents=c2p, propagate=True)["ia_fmax"]
        )
        knn_cafa = float(
            ia_fmax_cafa(Pk_t, Y_t, ia, child_to_parents=c2p, propagate=True)["ia_fmax"]
        )
        hpsa_cafa = float(
            ia_fmax_cafa(Ph_t, Y_t, ia, child_to_parents=c2p, propagate=True)["ia_fmax"]
        )
        row = {
            "w_knn": best_w[0], "w_hpsa": best_w[1], "w_ipr": best_w[2],
            "val_ia_fast": best_val,
            "test_ia_cafa": ia_cafa,
            "test_knn_cafa": knn_cafa,
            "test_lora_hpsa_cafa": hpsa_cafa,
        }
        report["per_ns"][ns] = row
        test_ias.append(ia_cafa)
        print(
            f"[iter7] {ns} LTR={ia_cafa:.4f} knn={knn_cafa:.4f} lora_hpsa={hpsa_cafa:.4f}",
            flush=True,
        )
        del Yd_v, Pk_v, Ph_v, Pi_v
        torch.cuda.empty_cache()

    mean_ia = float(np.mean(test_ias))
    report["test_ia_fw_mean_primary"] = mean_ia
    report["gap_vs_higo_r2"] = mean_ia - HIGO
    report["passed"] = mean_ia > HIGO
    report["sota_claim_allowed"] = False
    (OUT / "iter7_result.json").write_text(json.dumps(report, indent=2))
    (OUT / "claim_gate.json").write_text(json.dumps({
        "bars": {"higo_r2": HIGO, "gogpt_beam": 0.6866},
        "passed": report["passed"],
        "sota_claim_allowed": False,
        "checks": {
            "claim_ia_fw_mean": mean_ia,
            "gaps": {"vs_higo_r2": mean_ia - HIGO, "vs_gogpt": mean_ia - 0.6866},
            "per_ns": report["per_ns"],
        },
        "note": "LoRA Ph LTR; multi-seed still required for paper claim",
    }, indent=2))
    print(json.dumps({
        "test_ia_fw_mean_primary": mean_ia,
        "gap_vs_higo_r2": mean_ia - HIGO,
        "vs_iter6b": mean_ia - 0.704949856712367,
    }, indent=2), flush=True)
    print(f"[iter7] wrote {OUT / 'iter7_result.json'}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
