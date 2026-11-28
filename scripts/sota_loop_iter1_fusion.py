#!/usr/bin/env python3
"""SOTA loop iter-1: optimize inherited InterLabelGO+ on frozen HPSA checkpoints.

1) Dump HPSA/knn score matrices from phase1_full_tri (one forward).
2) Val-sweep α, k, id_mode, hi_id_floor with cafaeval-faithful IA-Fmax.
3) Apply best to test; write claim_gate under a new run dir.
4) Exit 0 iff test IA-Fw_mean_primary ≥ HiGO-R2 0.7178; else exit 1 (next: LoRA).

Novelty angle: paper-faithful mean-top5 ID̄ + triangulation-driven hi-ID neural
floor — careful optimization of the inherited InterLabelGO+ operator, not a MoE.
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.blend import (
    blend_identity_vector,
    hard_identity_bin_blend,
    interlabelgo_dynamic_blend,
)
from pipeline.cafaeval_scorer import build_parent_index, ia_fmax_cafa
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.evaluate import _score_split
from pipeline.feature_extraction import build_embeddings, load_pooled
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology
from pipeline.model import build_model
from pipeline.train import ResidueGODataset, _collate

HIGO_R2 = 0.7178
CKPT_DIR = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_tri"
)
OUT_DIR = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter1_fusion"
)


def _ia(P: np.ndarray, Y, ia, c2p) -> float:
    return float(ia_fmax_cafa(P, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])


def dump_scores(cfg, bundle, hb, model_bundle, embed_root, device, split_name: str) -> dict:
    from pipeline.feature_extraction import load_pooled as _lp

    residue_dim = int(model_bundle["residue_dim"])
    pooled_dim = int(model_bundle["pooled_dim"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    max_len = int(cfg["encoder"].get("window", 1022))
    pooled, ids = _lp(embed_root, split_name)
    split = getattr(bundle, split_name)
    assert ids == list(split.ids)
    bs = min(int(cfg["train"].get("batch_size", 8)), int(cfg["train"].get("residue_batch_size", 4)))
    out = {}
    for ns in cfg["eval"]["namespaces"]:
        ckpt = CKPT_DIR / ns / "best.pt"
        hpsa = model_bundle["hpsa"][ns].to(dev)
        mean_pool = model_bundle["mean_pool"][ns].to(dev)
        state = torch.load(ckpt, map_location=dev, weights_only=False)
        hpsa.load_state_dict(state["hpsa"])
        mean_pool.load_state_dict(state["mean_pool"])
        ds = ResidueGODataset(split_name, bundle, embed_root, hb, ns, max_len=max_len, pooled=pooled)
        loader = DataLoader(
            ds, batch_size=bs, shuffle=False, num_workers=0,
            collate_fn=lambda b: _collate(b, residue_dim, pooled_dim, True),
        )
        Lh, Lm, Pk, Y = _score_split(hpsa, mean_pool, loader, dev, residue_dim)
        Ph = 1 / (1 + np.exp(-np.clip(Lh, -20, 20)))
        out[ns] = {
            "Ph": Ph.astype(np.float32),
            "Pk": np.asarray(Pk, dtype=np.float32),
            "Y": Y,
            "ia": np.array([bundle.ia.get(t, 0.0) for t in bundle.vocab[ns]], np.float32),
            "c2p": build_parent_index(bundle.vocab[ns], bundle.meta.get("term_parents") or {}),
        }
        print(f"[dump] {split_name}/{ns}: Ph={Ph.shape} Pk={Pk.shape}", flush=True)
    out["ids"] = list(split.ids)
    out["bins"] = [hb.identity_bin.get(pid, "no_hit") for pid in split.ids]
    return out


def score_primary(dump, ids_vec, *, alpha, k, hi_floor, hi_thr) -> float:
    ias = []
    for ns, d in dump.items():
        if ns in ("ids", "bins"):
            continue
        P = interlabelgo_dynamic_blend(
            d["Pk"], d["Ph"], ids_vec, alpha=alpha, k=k,
            hi_id_thr=hi_thr, hi_id_floor=hi_floor,
        )
        ias.append(_ia(P, d["Y"], d["ia"], d["c2p"]))
    return float(np.mean(ias)) if ias else 0.0


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    cfg["train"]["output_dir"] = str(OUT_DIR)
    cfg["experiment_name"] = "phase1_sota_iter1_fusion"
    # Force cafaeval path + paper ID̄; floor tuned below
    cfg["model"]["interlabel_id_mode"] = "mean_top5"
    cfg["model"]["interlabel_id_topk"] = 5

    print("[iter1] loading DataBundle + knn_sharp + embeds + models", flush=True)
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    embed_root = build_embeddings(cfg, bundle, device=device)
    meta = json.loads((embed_root / "meta.json").read_text())
    pooled_dim = int(meta["hidden"])
    residue_dim = int(meta.get("residue_dim") or pooled_dim)
    model_bundle = build_model(cfg, bundle, residue_dim=residue_dim, pooled_dim=pooled_dim)

    cache_path = OUT_DIR / "score_cache.npz"
    meta_path = OUT_DIR / "score_cache_meta.json"
    if cache_path.exists() and meta_path.exists():
        print(f"[iter1] reusing score cache {cache_path}", flush=True)
        # rebuild dump structure from npz is awkward for sparse Y — re-dump if missing pickles
        import pickle
        pkl = OUT_DIR / "score_cache.pkl"
        if not pkl.exists():
            print("[iter1] pickle missing — re-dumping", flush=True)
            val_dump = dump_scores(cfg, bundle, hb, model_bundle, embed_root, device, "val")
            test_dump = dump_scores(cfg, bundle, hb, model_bundle, embed_root, device, "test")
            with open(pkl, "wb") as f:
                pickle.dump({"val": val_dump, "test": test_dump}, f)
        else:
            with open(pkl, "rb") as f:
                packed = pickle.load(f)
            val_dump, test_dump = packed["val"], packed["test"]
    else:
        val_dump = dump_scores(cfg, bundle, hb, model_bundle, embed_root, device, "val")
        test_dump = dump_scores(cfg, bundle, hb, model_bundle, embed_root, device, "test")
        import pickle
        with open(OUT_DIR / "score_cache.pkl", "wb") as f:
            pickle.dump({"val": val_dump, "test": test_dump}, f)
        meta_path.write_text(json.dumps({"ckpt": str(CKPT_DIR), "n_val": len(val_dump["ids"]),
                                         "n_test": len(test_dump["ids"])}, indent=2))
        cache_path.write_text("ok")  # marker

    # Identity vectors
    id_max_val = blend_identity_vector(val_dump["ids"], hb, mode="max")
    id_mt5_val = blend_identity_vector(val_dump["ids"], hb, mode="mean_top5", top_k=5)
    id_max_test = blend_identity_vector(test_dump["ids"], hb, mode="max")
    id_mt5_test = blend_identity_vector(test_dump["ids"], hb, mode="mean_top5", top_k=5)

    alphas = [0.20, 0.25, 0.30, 0.33, 0.40, 0.50]
    ks = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    floors = [None, 0.08, 0.12, 0.15, 0.20, 0.25]
    modes = [("mean_top5", id_mt5_val, id_mt5_test), ("max", id_max_val, id_max_test)]

    best = {"val": -1.0}
    rows = []
    print("[iter1] sweeping InterLabelGO+ (α,k,mode,hi_floor) on VAL cafaeval IA-Fw", flush=True)
    for mode_name, id_v, id_t in modes:
        for alpha, k, floor in product(alphas, ks, floors):
            # silence blend prints during sweep
            import io
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()):
                v = score_primary(val_dump, id_v, alpha=alpha, k=k, hi_floor=floor, hi_thr=0.95)
            row = {"mode": mode_name, "alpha": alpha, "k": k, "hi_floor": floor, "val_ia": v}
            rows.append(row)
            if v > best["val"]:
                best = {**row, "val": v, "id_test": id_t, "id_val": id_v}
            print(f"  mode={mode_name} α={alpha:.2f} k={k:.1f} floor={floor} -> val IA-Fw={v:.4f}",
                  flush=True)

    print(f"[iter1] BEST val: {best}", flush=True)
    # Test with best
    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()):
        test_ia = score_primary(
            test_dump, best["id_test"],
            alpha=best["alpha"], k=best["k"], hi_floor=best["hi_floor"], hi_thr=0.95,
        )
        # also per-ns detail
        per = {}
        for ns, d in test_dump.items():
            if ns in ("ids", "bins"):
                continue
            P = interlabelgo_dynamic_blend(
                d["Pk"], d["Ph"], best["id_test"],
                alpha=best["alpha"], k=best["k"], hi_id_thr=0.95, hi_id_floor=best["hi_floor"],
            )
            Ph_ia = _ia(d["Ph"], d["Y"], d["ia"], d["c2p"])
            Pk_ia = _ia(d["Pk"], d["Y"], d["ia"], d["c2p"])
            hard = hard_identity_bin_blend(d["Pk"], d["Ph"], test_dump["bins"])
            hard_ia = _ia(hard, d["Y"], d["ia"], d["c2p"])
            prim = _ia(P, d["Y"], d["ia"], d["c2p"])
            per[ns] = {
                "primary": prim, "knn": Pk_ia, "hpsa": Ph_ia, "hard": hard_ia,
                "IL_beats_hard": prim >= hard_ia,
            }

    gap = test_ia - HIGO_R2
    result = {
        "iter": 1,
        "method": "val-tuned InterLabelGO+ (mean_top5/max + hi_id_floor) on frozen HPSA",
        "best_val": {k: best[k] for k in ("mode", "alpha", "k", "hi_floor", "val") if k in best},
        "test_ia_fw_mean_primary": test_ia,
        "gap_vs_higo_r2": gap,
        "per_ns_test": per,
        "bars": {"higo_r2": HIGO_R2, "higo_r2_knn": 0.7206, "gogpt_beam": 0.6866},
        "passed": bool(test_ia >= HIGO_R2),
        "sota_claim_allowed": bool(test_ia >= HIGO_R2),
        "next_if_fail": "Schmirler live LoRA (frozen cache cannot close ~0.03 gap alone)",
        "sweep_n": len(rows),
    }
    (OUT_DIR / "iter1_fusion_result.json").write_text(json.dumps(result, indent=2))
    (OUT_DIR / "iter1_fusion_sweep.json").write_text(json.dumps(rows, indent=2))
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
        "note": "Iter-1 fusion optimize; cafaeval-faithful IA. Multi-seed still required for paper claim.",
    }, indent=2))

    # Persist winning params into a yaml snippet for next train
    (OUT_DIR / "winning_fusion.json").write_text(json.dumps({
        "interlabel_alpha": best["alpha"],
        "interlabel_k": best["k"],
        "interlabel_id_mode": best["mode"],
        "interlabel_id_topk": 5,
        "interlabel_hi_id_thr": 0.95,
        "interlabel_hi_id_floor": best["hi_floor"],
    }, indent=2))

    print(json.dumps(result, indent=2), flush=True)
    print(
        f"[iter1] test IA-Fw={test_ia:.4f} gap vs HiGO-R2={gap:+.4f} "
        f"passed={result['passed']}",
        flush=True,
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
