#!/usr/bin/env python3
"""SOTA loop iter-2: Schmirler live LoRA + tuned InterLabelGO+ fusion.

Warm-start HPSA from phase1_full_tri, joint-train ESM2 LoRA(q,v,r=8)+HPSA,
re-embed with adapters, evaluate cafaeval IA, claim vs HiGO-R2 0.7178.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.feature_extraction import build_embeddings, embed_dir
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology
from pipeline.lora_live import run_training_live_lora
from pipeline.model import build_model

HIGO_R2 = 0.7178
CKPT_SRC = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_tri"
)
OUT_DIR = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter2_lora"
)
WIN_FUSION = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/winning_fusion.json"
)


def warm_start_hpsa(model_bundle, src: Path) -> None:
    for ns, hpsa in model_bundle["hpsa"].items():
        ckpt = src / ns / "best.pt"
        if not ckpt.exists():
            print(f"[iter2] no warm start for {ns}", flush=True)
            continue
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = hpsa.load_state_dict(state["hpsa"], strict=False)
        print(
            f"[iter2] warm-start {ns} from {ckpt} "
            f"missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )


def reembed_with_lora(cfg, bundle, device, adapter_dirs: dict) -> Path:
    """Encode all splits with LoRA adapters (one NS adapter — use MFO or first).

    For simplicity use the first available adapter; LoRA is sequence-encoder-level
    so MFO/BPO/CCO adapters differ — we re-embed **per NS** is ideal but costly.
    Practical compromise: use BPO adapter (largest label space / hardest) if present,
    else first available.
    """
    from pipeline.esm_encoder import EsmEncoder
    from transformers import AutoTokenizer, AutoModel
    from peft import PeftModel
    import torch.nn.functional as F

    pick = adapter_dirs.get("BPO") or adapter_dirs.get("MFO") or next(iter(adapter_dirs.values()))
    print(f"[iter2] re-embed with LoRA adapter={pick}", flush=True)

    enc = dict(cfg["encoder"])
    enc["peft"] = None  # load base then attach saved adapter
    enc["rebuild"] = True
    cfg2 = dict(cfg)
    cfg2["encoder"] = enc
    # Distinct cache key via experiment name in embed_dir — force new root
    ckpt = enc.get("checkpoint") or "facebook/esm2_t12_35M_UR50D"
    out = Path(cfg["data"]["cache_root"]) / f"embeds_lora_iter2_{Path(pick).parent.name}"
    # Use MFO folder name as tag; clearer:
    out = Path(cfg["data"]["cache_root"]) / "embeds_lora_iter2_schmirler"
    if (out / "meta.json").exists() and not enc.get("rebuild"):
        print(f"[iter2] reusing lora embeds {out}", flush=True)
        return out
    out.mkdir(parents=True, exist_ok=True)

    # Copy projector from frozen embed cache
    frozen = build_embeddings(cfg, bundle, device=device)  # reuse if present
    W = np.load(frozen / "residue_proj.npy").astype(np.float32)
    np.save(out / "residue_proj.npy", W)
    meta = json.loads((frozen / "meta.json").read_text())
    meta["lora_adapter"] = str(pick)
    meta["note"] = "Schmirler LoRA re-embed iter2"

    dev = torch.device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(ckpt, cache_dir=cfg["data"]["cache_dir"])
    base = AutoModel.from_pretrained(ckpt, cache_dir=cfg["data"]["cache_dir"])
    model = PeftModel.from_pretrained(base, str(pick))
    model.eval().to(dev)
    if dtype == torch.bfloat16:
        model.to(dtype)

    window = int(enc.get("window", 1022))
    max_L = int(enc.get("max_encode_len", 4096))
    batch_seqs = int(enc.get("embed_batch_seqs", 4))
    proj_dim = int(enc.get("per_residue_dim") or 256)
    W_t = torch.as_tensor(W, device=dev, dtype=torch.float32)

    from pipeline.feature_extraction import _encode_batch

    for split in (bundle.train, bundle.val, bundle.test):
        split_dir = out / split.name
        split_dir.mkdir(exist_ok=True)
        res_dir = split_dir / "residue"
        res_dir.mkdir(exist_ok=True)
        pools, ids = [], []
        for start in range(0, len(split), batch_seqs):
            batch_ids = split.ids[start:start + batch_seqs]
            batch_seq = [s[:max_L] for s in split.sequences[start:start + batch_seqs]]
            p, r = _encode_batch(model, tok, batch_seq, window=window, device=dev, dtype=dtype)
            for pid, pool, res in zip(batch_ids, p, r):
                pools.append(pool)
                ids.append(pid)
                proj = (res.astype(np.float32) @ W).astype(np.float16)
                np.save(res_dir / f"{pid}.npy", proj)
            if (start // batch_seqs) % 50 == 0:
                print(f"[iter2-embed] {split.name} {start}/{len(split)}", flush=True)
        np.save(split_dir / "pooled.npy", np.stack(pools, axis=0))
        (split_dir / "ids.json").write_text(json.dumps(ids))
        print(f"[iter2-embed] wrote {split.name} n={len(ids)}", flush=True)

    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[iter2] lora embeds ready -> {out}", flush=True)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    cfg["train"]["output_dir"] = str(OUT_DIR)
    cfg["experiment_name"] = "phase1_sota_iter2_lora"
    # Live LoRA
    cfg["ablations"] = dict(cfg.get("ablations") or {})
    cfg["ablations"]["lora"] = True
    cfg["encoder"] = dict(cfg["encoder"])
    cfg["encoder"]["peft"] = {
        "r": 8, "lora_alpha": 8, "target_modules": ["query", "value"], "lora_dropout": 0.0,
    }
    # Shorter schedule for first LoRA pass (can extend if promising)
    cfg["train"] = dict(cfg["train"])
    cfg["train"]["epochs"] = 6
    cfg["train"]["lora_epochs"] = 6
    cfg["train"]["patience"] = 3
    # 35M + LoRA fits large batches on 80GB; bs=2 was ~30h/epoch
    cfg["train"]["residue_batch_size"] = 16
    cfg["train"]["batch_size"] = 16
    cfg["train"]["lora_lr"] = 5e-4
    cfg["encoder"]["max_encode_len"] = 1022  # match window; avoid double truncate noise
    # Fusion from iter1
    if WIN_FUSION.exists():
        fus = json.loads(WIN_FUSION.read_text())
        cfg["model"] = dict(cfg["model"])
        cfg["model"].update(fus)
        print(f"[iter2] fusion from iter1: {fus}", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("[iter2] data + knn + frozen embeds (for projector)", flush=True)
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)
    embed_root = build_embeddings(cfg, bundle, device=device)
    meta = json.loads((embed_root / "meta.json").read_text())
    pooled_dim = int(meta["hidden"])
    residue_dim = int(meta.get("residue_dim") or pooled_dim)
    model_bundle = build_model(cfg, bundle, residue_dim=residue_dim, pooled_dim=pooled_dim)
    warm_start_hpsa(model_bundle, CKPT_SRC)

    print("[iter2] === live LoRA train ===", flush=True)
    train_result = run_training_live_lora(
        cfg, bundle, hb, model_bundle, device=device, embed_root=embed_root,
    )
    (OUT_DIR / "train_result.json").write_text(json.dumps(train_result, indent=2))

    adapter_dirs = {}
    for ns, r in train_result.get("per_ns", {}).items():
        p = OUT_DIR / ns / "lora_adapter"
        if p.exists():
            adapter_dirs[ns] = str(p)
    if not adapter_dirs:
        print("[iter2] ERROR: no LoRA adapters saved", flush=True)
        return 2

    print("[iter2] === re-embed with LoRA ===", flush=True)
    # Force rebuild flag for reembed helper
    cfg["encoder"]["rebuild"] = True
    lora_embeds = reembed_with_lora(cfg, bundle, device, adapter_dirs)

    print("[iter2] === evaluate val+test ===", flush=True)
    from pipeline.evaluate import run_evaluation
    # Reload HPSA bests into model_bundle
    for ns in model_bundle["hpsa"]:
        ckpt = OUT_DIR / ns / "best.pt"
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            model_bundle["hpsa"][ns].load_state_dict(state["hpsa"], strict=False)

    val_metrics = run_evaluation(
        cfg, bundle, hb, model_bundle, train_result,
        device=device, embed_root=lora_embeds, split_name="val",
    )
    test_metrics = run_evaluation(
        cfg, bundle, hb, model_bundle, train_result,
        device=device, embed_root=lora_embeds, split_name="test",
    )
    ia = float(test_metrics.get("ia_fw_mean_primary") or 0.0)
    gap = ia - HIGO_R2
    result = {
        "iter": 2,
        "method": "Schmirler live LoRA + iter1-tuned InterLabelGO+",
        "test_ia_fw_mean_primary": ia,
        "val_ia_fw_mean_primary": val_metrics.get("ia_fw_mean_primary"),
        "gap_vs_higo_r2": gap,
        "passed": bool(ia >= HIGO_R2),
        "sota_claim_allowed": bool(ia >= HIGO_R2),
        "train_fw_mean": train_result.get("fw_mean"),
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
    print(f"[iter2] test IA-Fw={ia:.4f} gap={gap:+.4f} passed={result['passed']}", flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
