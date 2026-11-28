#!/usr/bin/env python3
"""Iter3: score each NS with *its own* LoRA adapter embeds (fixes iter2 BPO-only re-embed).

For each namespace: encode val+test with that NS adapter → HPSA ckpt → InterLabelGO+.
Mean of 3 NS cafaeval IA-Fw vs HiGO-R2 0.7178.
"""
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

from pipeline.blend import blend_identity_vector, interlabelgo_dynamic_blend
from pipeline.cafaeval_scorer import build_parent_index, ia_fmax_cafa
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.feature_extraction import _encode_batch
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology
from pipeline.model import build_model
from pipeline.retrieval_baselines import prior_matrix
from torch.utils.data import DataLoader
from pipeline.train import ResidueGODataset, _collate
from pipeline.evaluate import _score_split

HIGO_R2 = 0.7178
OUT = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter3_perns")
LORA_RUN = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter2_lora")
FROZEN = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/v2_cache/"
    "embeds_8952ee31c350_facebook__esm2_t12_35M_UR50D_r256"
)
WIN = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/winning_fusion.json"
)


def encode_split(model, tok, split, W, *, window, max_L, batch_seqs, device, dtype, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = out_dir / "residue"
    res_dir.mkdir(exist_ok=True)
    pools, ids = [], []
    for start in range(0, len(split), batch_seqs):
        batch_ids = split.ids[start:start + batch_seqs]
        batch_seq = [s[:max_L] for s in split.sequences[start:start + batch_seqs]]
        with torch.no_grad():
            p, r = _encode_batch(model, tok, batch_seq, window=window, device=device, dtype=dtype)
        for pid, pool, res in zip(batch_ids, p, r):
            pools.append(pool)
            ids.append(pid)
            np.save(res_dir / f"{pid}.npy", (res.astype(np.float32) @ W).astype(np.float16))
        if (start // batch_seqs) % 40 == 0:
            print(f"  embed {out_dir.name} {start}/{len(split)}", flush=True)
    np.save(out_dir / "pooled.npy", np.stack(pools, 0))
    (out_dir / "ids.json").write_text(json.dumps(ids))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    cfg["train"]["output_dir"] = str(OUT)
    if WIN.exists():
        cfg["model"] = dict(cfg["model"])
        cfg["model"].update(json.loads(WIN.read_text()))
    fus = cfg["model"]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bundle = build_data_bundle(cfg)
    hb = as_homology_bundle(build_sharpened_homology(cfg, bundle))
    W = np.load(FROZEN / "residue_proj.npy").astype(np.float32)
    meta = json.loads((FROZEN / "meta.json").read_text())
    pooled_dim = int(meta["hidden"])
    residue_dim = int(meta.get("residue_dim") or 256)
    model_bundle = build_model(cfg, bundle, residue_dim=residue_dim, pooled_dim=pooled_dim)

    ckpt_name = cfg["encoder"].get("checkpoint") or "facebook/esm2_t12_35M_UR50D"
    tok = AutoTokenizer.from_pretrained(ckpt_name, cache_dir=cfg["data"]["cache_dir"])
    window = int(cfg["encoder"].get("window", 1022))
    max_L = 4096
    batch_seqs = 8
    dev = torch.device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    per = {}
    for ns in cfg["eval"]["namespaces"]:
        adapter = LORA_RUN / ns / "lora_adapter"
        hpsa_ckpt = LORA_RUN / ns / "best.pt"
        emb_root = OUT / f"embeds_{ns}"
        print(f"[iter3] {ns}: adapter={adapter}", flush=True)
        if not (emb_root / "test" / "pooled.npy").exists():
            emb_root.mkdir(parents=True, exist_ok=True)
            base = AutoModel.from_pretrained(ckpt_name, cache_dir=cfg["data"]["cache_dir"])
            model = PeftModel.from_pretrained(base, str(adapter))
            model.eval().to(dev)
            if dtype == torch.bfloat16:
                model.to(dtype)
            (emb_root / "meta.json").write_text(json.dumps({**meta, "ns": ns, "adapter": str(adapter)}, indent=2))
            np.save(emb_root / "residue_proj.npy", W)
            for split in (bundle.val, bundle.test):  # skip train — eval only
                encode_split(
                    model, tok, split, W, window=window, max_L=max_L,
                    batch_seqs=batch_seqs, device=dev, dtype=dtype,
                    out_dir=emb_root / split.name,
                )
            del model, base
            torch.cuda.empty_cache()
        else:
            print(f"[iter3] reuse embeds {emb_root}", flush=True)

        state = torch.load(hpsa_ckpt, map_location="cpu", weights_only=False)
        model_bundle["hpsa"][ns].load_state_dict(state["hpsa"], strict=False)
        # score test
        split_name = "test"
        pooled, ids = __import__("pipeline.feature_extraction", fromlist=["load_pooled"]).load_pooled(emb_root, split_name)
        split = getattr(bundle, split_name)
        assert ids == list(split.ids)
        ds = ResidueGODataset(split_name, bundle, emb_root, hb, ns, max_len=window, pooled=pooled)
        loader = DataLoader(
            ds, batch_size=16, shuffle=False, num_workers=0,
            collate_fn=lambda b: _collate(b, residue_dim, pooled_dim, True),
        )
        hpsa = model_bundle["hpsa"][ns].to(dev)
        mean_pool = model_bundle["mean_pool"][ns].to(dev)
        Lh, Lm, Pk, Y = _score_split(hpsa, mean_pool, loader, dev, residue_dim)
        Ph = 1 / (1 + np.exp(-np.clip(Lh, -20, 20)))
        idv = blend_identity_vector(
            split.ids, hb,
            mode=str(fus.get("interlabel_id_mode", "mean_top5")),
            top_k=int(fus.get("interlabel_id_topk", 5)),
        )
        floor = fus.get("interlabel_hi_id_floor")
        P = interlabelgo_dynamic_blend(
            Pk, Ph, idv,
            alpha=float(fus.get("interlabel_alpha", 0.25)),
            k=float(fus.get("interlabel_k", 4.0)),
            hi_id_thr=float(fus.get("interlabel_hi_id_thr", 0.95)),
            hi_id_floor=None if floor is None else float(floor),
        )
        ia = np.array([bundle.ia.get(t, 0.0) for t in bundle.vocab[ns]], np.float32)
        c2p = build_parent_index(bundle.vocab[ns], bundle.meta.get("term_parents") or {})
        prim = float(ia_fmax_cafa(P, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])
        knn = float(ia_fmax_cafa(Pk, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])
        hpsa_ia = float(ia_fmax_cafa(Ph, Y, ia, child_to_parents=c2p, propagate=True)["ia_fmax"])
        per[ns] = {"primary": prim, "knn": knn, "hpsa": hpsa_ia}
        print(f"[iter3] test/{ns}: primary={prim:.4f} knn={knn:.4f} hpsa={hpsa_ia:.4f}", flush=True)

    mean = float(np.mean([per[ns]["primary"] for ns in per]))
    gap = mean - HIGO_R2
    result = {
        "iter": 3,
        "method": "per-NS LoRA adapter embeds + HPSA + iter1 fusion",
        "test_ia_fw_mean_primary": mean,
        "gap_vs_higo_r2": gap,
        "per_ns_test": per,
        "passed": bool(mean >= HIGO_R2),
        "sota_claim_allowed": bool(mean >= HIGO_R2),
    }
    (OUT / "iter3_result.json").write_text(json.dumps(result, indent=2))
    (OUT / "claim_gate.json").write_text(json.dumps({
        "bars": {"higo_r2": HIGO_R2},
        "passed": result["passed"],
        "sota_claim_allowed": result["sota_claim_allowed"],
        "checks": {"claim_ia_fw_mean": mean, "gaps": {"vs_higo_r2": gap}, "per_ns": per},
    }, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(f"[iter3] test IA-Fw={mean:.4f} gap={gap:+.4f} passed={result['passed']}", flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
