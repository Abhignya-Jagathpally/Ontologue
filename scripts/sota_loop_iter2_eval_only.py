#!/usr/bin/env python3
"""Resume iter2 after LoRA train: re-embed with adapters + cafaeval eval + claim_gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.evaluate import run_evaluation
from pipeline.feature_extraction import _encode_batch
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology
from pipeline.model import build_model

HIGO_R2 = 0.7178
OUT_DIR = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter2_lora"
)
FROZEN_EMBEDS = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/v2_cache/"
    "embeds_8952ee31c350_facebook__esm2_t12_35M_UR50D_r256"
)
WIN_FUSION = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/winning_fusion.json"
)


def reembed_lora(cfg, bundle, device: str) -> Path:
    pick = OUT_DIR / "BPO" / "lora_adapter"
    if not pick.exists():
        pick = OUT_DIR / "MFO" / "lora_adapter"
    out = Path(cfg["data"]["cache_root"]) / "embeds_lora_iter2_schmirler"
    if (out / "meta.json").exists() and (out / "test" / "pooled.npy").exists():
        print(f"[eval2] reusing {out}", flush=True)
        return out
    out.mkdir(parents=True, exist_ok=True)

    W = np.load(FROZEN_EMBEDS / "residue_proj.npy").astype(np.float32)
    np.save(out / "residue_proj.npy", W)
    meta = json.loads((FROZEN_EMBEDS / "meta.json").read_text())
    meta["lora_adapter"] = str(pick)
    meta["note"] = "Schmirler LoRA re-embed iter2 (BPO adapter)"

    ckpt = cfg["encoder"].get("checkpoint") or "facebook/esm2_t12_35M_UR50D"
    dev = torch.device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(ckpt, cache_dir=cfg["data"]["cache_dir"])
    base = AutoModel.from_pretrained(ckpt, cache_dir=cfg["data"]["cache_dir"])
    model = PeftModel.from_pretrained(base, str(pick))
    model.eval().to(dev)
    if dtype == torch.bfloat16:
        model.to(dtype)

    window = int(cfg["encoder"].get("window", 1022))
    max_L = int(cfg["encoder"].get("max_encode_len", 4096))
    batch_seqs = int(cfg["encoder"].get("embed_batch_seqs", 8))

    for split in (bundle.train, bundle.val, bundle.test):
        split_dir = out / split.name
        split_dir.mkdir(exist_ok=True)
        res_dir = split_dir / "residue"
        res_dir.mkdir(exist_ok=True)
        pools, ids = [], []
        for start in range(0, len(split), batch_seqs):
            batch_ids = split.ids[start:start + batch_seqs]
            batch_seq = [s[:max_L] for s in split.sequences[start:start + batch_seqs]]
            with torch.no_grad():
                p, r = _encode_batch(model, tok, batch_seq, window=window, device=dev, dtype=dtype)
            for pid, pool, res in zip(batch_ids, p, r):
                pools.append(pool)
                ids.append(pid)
                proj = (res.astype(np.float32) @ W).astype(np.float16)
                np.save(res_dir / f"{pid}.npy", proj)
            if (start // batch_seqs) % 40 == 0:
                print(f"[eval2-embed] {split.name} {start}/{len(split)}", flush=True)
        np.save(split_dir / "pooled.npy", np.stack(pools, axis=0))
        (split_dir / "ids.json").write_text(json.dumps(ids))
        print(f"[eval2-embed] wrote {split.name} n={len(ids)}", flush=True)

    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[eval2] lora embeds ready -> {out}", flush=True)
    return out


def main() -> int:
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    cfg["train"]["output_dir"] = str(OUT_DIR)
    cfg["experiment_name"] = "phase1_sota_iter2_lora"
    if WIN_FUSION.exists():
        cfg["model"] = dict(cfg["model"])
        cfg["model"].update(json.loads(WIN_FUSION.read_text()))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("[eval2] data+knn", flush=True)
    bundle = build_data_bundle(cfg)
    hb = as_homology_bundle(build_sharpened_homology(cfg, bundle))

    print("[eval2] re-embed", flush=True)
    lora_embeds = reembed_lora(cfg, bundle, device)

    meta = json.loads((lora_embeds / "meta.json").read_text())
    pooled_dim = int(meta["hidden"])
    residue_dim = int(meta.get("residue_dim") or pooled_dim)
    model_bundle = build_model(cfg, bundle, residue_dim=residue_dim, pooled_dim=pooled_dim)
    for ns in model_bundle["hpsa"]:
        ckpt = OUT_DIR / ns / "best.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model_bundle["hpsa"][ns].load_state_dict(state["hpsa"], strict=False)
        print(f"[eval2] loaded {ckpt} epoch={state.get('epoch')} val_f={state.get('val_fmax')}", flush=True)

    train_result = json.loads((OUT_DIR / "train_result.json").read_text()) if (OUT_DIR / "train_result.json").exists() else {}
    print("[eval2] val", flush=True)
    val_metrics = run_evaluation(
        cfg, bundle, hb, model_bundle, train_result,
        device=device, embed_root=lora_embeds, split_name="val",
    )
    print("[eval2] test", flush=True)
    test_metrics = run_evaluation(
        cfg, bundle, hb, model_bundle, train_result,
        device=device, embed_root=lora_embeds, split_name="test",
    )
    ia = float(test_metrics.get("ia_fw_mean_primary") or 0.0)
    gap = ia - HIGO_R2
    result = {
        "iter": 2,
        "method": "Schmirler live LoRA + iter1-tuned InterLabelGO+ (cafaeval)",
        "test_ia_fw_mean_primary": ia,
        "val_ia_fw_mean_primary": val_metrics.get("ia_fw_mean_primary"),
        "gap_vs_higo_r2": gap,
        "passed": bool(ia >= HIGO_R2),
        "sota_claim_allowed": bool(ia >= HIGO_R2),
        "train_fw_mean": train_result.get("fw_mean"),
        "per_ns_val_fmax": {
            ns: r.get("best_val_fmax") for ns, r in (train_result.get("per_ns") or {}).items()
        },
    }
    (OUT_DIR / "iter2_lora_result.json").write_text(json.dumps(result, indent=2))
    (OUT_DIR / "claim_gate.json").write_text(json.dumps({
        "bars": {"higo_r2": HIGO_R2, "higo_r2_knn": 0.7206, "gogpt_beam": 0.6866},
        "passed": result["passed"],
        "sota_claim_allowed": result["sota_claim_allowed"],
        "checks": {"claim_ia_fw_mean": ia, "gaps": {"vs_higo_r2": gap}},
        "note": "Iter-2 LoRA; multi-seed still required for paper claim.",
    }, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(f"[eval2] test IA-Fw={ia:.4f} gap={gap:+.4f} passed={result['passed']}", flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
