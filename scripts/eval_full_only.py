#!/usr/bin/env python3
"""Eval-only resume for phase1_full (skips retrain)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.evaluate import run_evaluation
from pipeline.feature_extraction import build_embeddings
from pipeline.model import build_model
from pipeline.retrieval_baselines import build_homology


def main() -> int:
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    out = Path(cfg["train"]["output_dir"])
    device = "cuda:0"
    bundle = build_data_bundle(cfg)
    hb = build_homology(cfg, bundle)
    ckpt = cfg["encoder"]["checkpoint"]
    embed_root = build_embeddings(cfg, bundle, device=device, checkpoint=ckpt)
    meta = json.loads((embed_root / "meta.json").read_text())
    model_bundle = build_model(
        cfg, bundle,
        residue_dim=int(meta["residue_dim"]),
        pooled_dim=int(meta["hidden"]),
    )
    tr_path = out / "train_result.json"
    train_result = json.loads(tr_path.read_text()) if tr_path.exists() else {"fw_mean": 0.5455, "per_ns": {}}

    print("=== VAL ===", flush=True)
    val = run_evaluation(
        cfg, bundle, hb, model_bundle, train_result,
        device=device, embed_root=embed_root, split_name="val",
    )
    gate = {
        "fw_mean": val["fw_mean"],
        "bar": 0.35,
        "pass": val["fw_mean"] >= 0.35,
        "train_fw_mean": train_result.get("fw_mean"),
        "sota_bar_higo_r2": 0.7178,
        "beats_sota_val": val["fw_mean"] > 0.7178,
    }
    (out / "go_nogo_gate.json").write_text(json.dumps(gate, indent=2))
    print("GATE", json.dumps(gate), flush=True)

    print("=== TEST ===", flush=True)
    test = run_evaluation(
        cfg, bundle, hb, model_bundle, train_result,
        device=device, embed_root=embed_root, split_name="test",
    )
    (out / "eval_test.json").write_text(json.dumps(test, indent=2))
    summary = {
        "val_fw_mean": val["fw_mean"],
        "test_fw_mean": test["fw_mean"],
        "higo_r2_fw": 0.7178,
        "gogpt_beam": 0.6864,
        "bioreason_rl": 0.6490,
        "beats_higo_r2": test["fw_mean"] > 0.7178,
        "test_per_ns": {
            ns: {
                "hpsa_fmax": m["hpsa"]["fmax"],
                "hpsa_ia_fmax": m["hpsa"]["ia_fmax"],
                "hpsa_smin": m["hpsa"]["smin"],
                "hpsa_aupr": m["hpsa"]["aupr"],
                "hpsa_auc": m["hpsa"]["auc"],
                "hpsa_mcc": m["hpsa"]["mcc"],
                "mean_pool_fmax": m["mean_pool"]["fmax"],
                "knn_fmax": m["knn_transfer"]["fmax"],
            }
            for ns, m in test["per_ns"].items()
        },
    }
    (out / "sota_compare.json").write_text(json.dumps(summary, indent=2))
    print("SOTA_COMPARE", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
