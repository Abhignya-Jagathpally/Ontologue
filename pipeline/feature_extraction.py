"""Frozen ESM2 embedding cache.

Stores full-dim mean-pooled vectors and **projected** per-residue states
(default 256-d) so a full ESM2-3B residue dump stays inside storage quota
(~10× smaller than raw 2560-d caches).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from pipeline.config import log
from pipeline.data_loading import DataBundle, Split


def _slug(ckpt: str) -> str:
    return ckpt.replace("/", "__")


def embed_dir(cfg: dict, bundle: DataBundle, ckpt: str) -> Path:
    root = cfg["data"].get("cache_root") or cfg["data"].get("v2_cache_dir")
    proj = int(cfg["encoder"].get("per_residue_dim") or 256)
    return Path(root) / f"embeds_{bundle.meta['cache_key']}_{_slug(ckpt)}_r{proj}"


def _fit_projector(plm_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """Fixed Gaussian random projection (JL); saved with the cache for reuse."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 1.0 / np.sqrt(out_dim), size=(plm_dim, out_dim)).astype(np.float32)
    return W


@torch.inference_mode()
def _encode_batch(
    model, tokenizer, seqs: List[str], *, window: int, device: torch.device, dtype: torch.dtype,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    pooled, residues = [], []
    for seq in seqs:
        if len(seq) <= window:
            chunks = [seq]
        else:
            chunks = [seq[start:start + window] for start in range(0, len(seq), window)]
        tok = tokenizer(
            chunks, return_tensors="pt", padding=True, truncation=True,
            max_length=window + 2, add_special_tokens=True,
        )
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            out = model(**tok)
            hs = out.last_hidden_state
        reps = []
        for i, chunk in enumerate(chunks):
            L = len(chunk)
            h = hs[i, 1:1 + L].float().cpu().numpy().astype(np.float16)
            reps.append(h)
        res = np.concatenate(reps, axis=0)[: len(seq)]
        pool = res.astype(np.float32).mean(axis=0).astype(np.float16)
        pooled.append(pool)
        residues.append(res)
    return pooled, residues


def build_embeddings(
    cfg: dict,
    bundle: DataBundle,
    *,
    device: Optional[str] = None,
    checkpoint: Optional[str] = None,
) -> Path:
    enc = cfg["encoder"]
    ckpt = checkpoint or enc.get("checkpoint") or "facebook/esm2_t12_35M_UR50D"
    out = embed_dir(cfg, bundle, ckpt)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    if meta_path.exists() and not cfg["data"].get("rebuild", False) and not enc.get("rebuild", False):
        log("feature_extraction", f"reusing embedding cache {out}")
        print(json.dumps(json.loads(meta_path.read_text()), indent=2))
        return out

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            free = []
            for i in range(torch.cuda.device_count()):
                free_mem, _ = torch.cuda.mem_get_info(i)
                free.append((free_mem, i))
            free.sort(reverse=True)
            device = f"cuda:{free[0][1]}"
            print(f"[feature_extraction] selected {device} "
                  f"(free_mem ranking={[ (f'cuda:{i}', f'{m/1e9:.1f}GB') for m,i in free ]})")
        except Exception as e:
            print(f"[feature_extraction] mem_get_info failed ({e}); using {device}")

    dev = torch.device(device)
    dtype = torch.bfloat16 if enc.get("dtype", "bfloat16") == "bfloat16" and dev.type == "cuda" else torch.float16
    window = int(enc.get("window", 1022))
    proj_dim = int(enc.get("per_residue_dim") or 256)
    print(f"[feature_extraction] loading frozen {ckpt} on {dev} dtype={dtype} "
          f"window={window} residue_proj={proj_dim}")
    tok = AutoTokenizer.from_pretrained(ckpt, cache_dir=cfg["data"]["cache_dir"])
    model = AutoModel.from_pretrained(ckpt, cache_dir=cfg["data"]["cache_dir"])
    model.eval().to(dev)
    if dtype in (torch.bfloat16, torch.float16) and dev.type == "cuda":
        model.to(dtype)

    plm_dim = int(model.config.hidden_size)
    W = _fit_projector(plm_dim, proj_dim, int(cfg.get("seed", 42)))
    np.save(out / "residue_proj.npy", W)
    print(f"[feature_extraction] residue projector {plm_dim}->{proj_dim} "
          f"(quota-safe; raw 3B residue dump retired)")

    batch_seqs = int(enc.get("embed_batch_seqs", 4 if "3B" in ckpt else 8))
    counts = {}
    for split in (bundle.train, bundle.val, bundle.test):
        split_dir = out / split.name
        split_dir.mkdir(exist_ok=True)
        pooled_path = split_dir / "pooled.npy"
        index_path = split_dir / "ids.json"
        res_dir = split_dir / "residue"
        res_dir.mkdir(exist_ok=True)
        if pooled_path.exists() and index_path.exists() and not enc.get("rebuild", False):
            print(f"[feature_extraction] skip {split.name} (cached)")
            counts[split.name] = len(json.loads(index_path.read_text()))
            continue
        pools = []
        ids = []
        max_L = int(enc.get("max_encode_len", 4096))
        for start in range(0, len(split), batch_seqs):
            batch_ids = split.ids[start:start + batch_seqs]
            batch_seq = [s[:max_L] for s in split.sequences[start:start + batch_seqs]]
            p, r = _encode_batch(model, tok, batch_seq, window=window, device=dev, dtype=dtype)
            for pid, pool, res in zip(batch_ids, p, r):
                pools.append(pool)
                ids.append(pid)
                # Project residues to proj_dim before disk write.
                proj = (res.astype(np.float32) @ W).astype(np.float16)
                np.save(res_dir / f"{pid}.npy", proj)
            if (start // batch_seqs) % 20 == 0:
                print(f"[feature_extraction] {split.name} {start}/{len(split)}", flush=True)
        np.save(pooled_path, np.stack(pools, axis=0))
        index_path.write_text(json.dumps(ids))
        counts[split.name] = len(ids)
        print(f"[feature_extraction] wrote {split.name}: pooled={pooled_path} n={len(ids)} "
              f"residue_dim={proj_dim}")

    meta = {
        "checkpoint": ckpt,
        "window": window,
        "dtype": str(dtype),
        "counts": counts,
        "cache_key": bundle.meta["cache_key"],
        "hidden": plm_dim,           # pooled dim
        "residue_dim": proj_dim,     # HPSA input dim
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    log("feature_extraction", f"embedding cache ready -> {out}")
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def load_pooled(embed_root: Path, split: str) -> Tuple[np.ndarray, List[str]]:
    ids = json.loads((embed_root / split / "ids.json").read_text())
    X = np.load(embed_root / split / "pooled.npy")
    return X, ids


def load_residue(embed_root: Path, split: str, pid: str) -> np.ndarray:
    return np.load(embed_root / split / "residue" / f"{pid}.npy")
