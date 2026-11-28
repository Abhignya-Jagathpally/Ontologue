"""Schmirler live LoRA path for HPSA (methodological debt closer).

Frozen-cache HPSA cannot backprop into ESM. This module trains:
  seq → ESM2+LoRA(q,v,r=8) → fixed residue projector → HPSA → BCE

Embeddings are NOT pre-cached; LoRA adapters + HPSA train jointly.
After best val, optionally re-cache embeds for fast eval (encode once).

Literature: Schmirler, Heinzinger, Rost, Nat Commun 2024.
GUARDRAILS: q,v r=8 only — no DoRA / fat all-layer LoRA.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pipeline.config import log
from pipeline.esm_encoder import EsmEncoder
from pipeline.retrieval_baselines import prior_matrix
from pipeline.train import _fmax, _rare_pos_weight


class LiveSeqGODataset(Dataset):
    """Sequence-level dataset for live ESM+LoRA → HPSA training."""

    def __init__(self, split_name, bundle, hb, ns, *, max_encode_len=4096):
        split = getattr(bundle, split_name)
        self.ids = list(split.ids)
        self.sequences = [s[:max_encode_len] for s in split.sequences]
        self.Y = bundle.labels(split, ns).astype(np.float32)
        self.ipr = bundle.interpro_matrix(split).astype(np.float32)
        self.taxon = bundle.taxon_ids(split)
        self.P = prior_matrix(split, hb, ns).astype(np.float32)
        self.max_id = np.array([hb.best_pident.get(pid, 0.0) for pid in self.ids], np.float32)
        self.has_hit = np.array(
            [1.0 if hb.identity_bin.get(pid, "no_hit") != "no_hit" else 0.0 for pid in self.ids],
            np.float32,
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {
            "seq": self.sequences[i],
            "y": self.Y[i].toarray().ravel(),
            "ipr": self.ipr[i].toarray().ravel(),
            "taxon": int(self.taxon[i]),
            "p_knn": self.P[i].toarray().ravel(),
            "max_id": float(self.max_id[i]),
            "has_hit": float(self.has_hit[i]),
        }


def _collate_live(batch):
    seqs = [b["seq"] for b in batch]
    T = batch[0]["y"].shape[0]
    n_ipr = batch[0]["ipr"].shape[0]
    B = len(batch)
    y = torch.zeros(B, T)
    ipr = torch.zeros(B, n_ipr)
    taxon = torch.zeros(B, dtype=torch.long)
    p_knn = torch.zeros(B, T)
    max_id = torch.zeros(B)
    has_hit = torch.zeros(B)
    for i, b in enumerate(batch):
        y[i] = torch.from_numpy(b["y"])
        ipr[i] = torch.from_numpy(b["ipr"])
        taxon[i] = b["taxon"]
        p_knn[i] = torch.from_numpy(b["p_knn"])
        max_id[i] = b["max_id"]
        has_hit[i] = b["has_hit"]
    return seqs, y, ipr, taxon, p_knn, max_id, has_hit


def _project_residues(hidden, mask, W: torch.Tensor, max_len: int):
    """Apply fixed PCA/random projector; truncate to max_len; return residue, res_mask."""
    # hidden: B x Ltok x H (includes CLS/bos for ESM — use attention mask)
    B, L, H = hidden.shape
    # Drop special tokens roughly: keep positions where mask==1; ESM has bos at 0
    # Use full masked length then truncate to max_len residues (exclude padding)
    device = hidden.device
    out_res = []
    out_m = []
    lengths = mask.sum(1).tolist()
    for i in range(B):
        Li = int(lengths[i])
        # skip bos (index 0), drop eos (last)
        if Li <= 2:
            r = hidden[i, :1]
        else:
            r = hidden[i, 1 : Li - 1]
        if r.size(0) > max_len:
            r = r[:max_len]
        # project H -> d
        r = r.float() @ W  # L x d
        m = torch.ones(r.size(0), device=device)
        out_res.append(r)
        out_m.append(m)
    Lmax = max(r.size(0) for r in out_res)
    d = out_res[0].size(-1)
    residue = torch.zeros(B, Lmax, d, device=device)
    res_mask = torch.zeros(B, Lmax, device=device)
    for i, (r, m) in enumerate(zip(out_res, out_m)):
        residue[i, : r.size(0)] = r
        res_mask[i, : m.size(0)] = m
    return residue, res_mask


def train_namespace_live_lora(
    cfg, bundle, hb, model_bundle, ns, *, device, proj_W: np.ndarray
) -> dict:
    """Joint LoRA + HPSA train for one namespace (Schmirler path)."""
    # Ensure peft is on
    enc_cfg = dict(cfg.get("encoder") or {})
    if not enc_cfg.get("peft"):
        enc_cfg["peft"] = "lora"
    cfg_local = dict(cfg)
    cfg_local["encoder"] = enc_cfg

    hpsa = model_bundle["hpsa"][ns]
    residue_dim = int(model_bundle["residue_dim"])
    assert proj_W.shape[1] == residue_dim, f"proj {proj_W.shape} vs residue_dim={residue_dim}"

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    encoder = EsmEncoder(cfg_local, device=dev)
    encoder.model.train()  # LoRA adapters need train mode
    hpsa.to(dev)
    W = torch.as_tensor(proj_W, dtype=torch.float32, device=dev)

    max_len = int(cfg["encoder"].get("window", 1022))
    max_enc = int(cfg["encoder"].get("max_encode_len", 2048))  # tighter for live mem
    train_ds = LiveSeqGODataset("train", bundle, hb, ns, max_encode_len=max_enc)
    val_ds = LiveSeqGODataset("val", bundle, hb, ns, max_encode_len=max_enc)

    bs = int(cfg["train"].get("residue_batch_size", 4))  # live: keep small
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=0, collate_fn=_collate_live,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=_collate_live,
    )

    max_w = float(cfg["train"].get("imbalance", {}).get("max_pos_weight", 50.0))
    pos_weight = _rare_pos_weight(train_ds.Y, max_w).to(dev)
    ia = hpsa.ia.to(dev)

    # Train LoRA + HPSA; backbone base weights frozen by peft
    lora_params = [p for p in encoder.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        list(hpsa.parameters()) + lora_params,
        lr=float(cfg["train"].get("lora_lr", cfg["train"]["lr"])),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-2)),
    )
    epochs = int(cfg["train"].get("lora_epochs", cfg["train"]["epochs"]))
    patience = int(cfg["train"].get("patience", 4))
    out_dir = Path(cfg["train"]["output_dir"]) / ns
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f, stale, history = -1.0, 0, []
    best_path = out_dir / "best.pt"

    print(
        f"[lora_live] {ns}: train={len(train_ds)} val={len(val_ds)} bs={bs} "
        f"epochs={epochs} lora_params={sum(p.numel() for p in lora_params):,}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        hpsa.train()
        encoder.model.train()
        t0 = time.time()
        total, n_b = 0.0, 0
        for seqs, y, ipr, taxon, p_knn, max_id, has_hit in train_loader:
            y = y.to(dev)
            ipr, taxon = ipr.to(dev), taxon.to(dev)
            p_knn, max_id, has_hit = p_knn.to(dev), max_id.to(dev), has_hit.to(dev)
            hidden, attn = encoder.encode_residues(seqs)
            residue, mask = _project_residues(hidden, attn, W, max_len)
            logits, _ = hpsa(
                residue, mask, taxon=taxon, interpro=ipr,
                p_knn=p_knn, max_id=max_id, has_hit=has_hit,
            )
            bce = F.binary_cross_entropy_with_logits(
                logits, y, reduction="none", pos_weight=pos_weight,
            )
            loss = (bce * ia[None]).sum() / (ia.sum() * y.size(0) + 1e-8)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(hpsa.parameters()) + lora_params, 1.0,
            )
            opt.step()
            total += float(loss.item())
            n_b += 1
            if n_b % 200 == 0:
                print(f"[lora_live] {ns} epoch {epoch} step {n_b} loss={loss.item():.4f}", flush=True)
        train_loss = total / max(n_b, 1)

        hpsa.eval()
        encoder.model.eval()
        L_h, Ys = [], []
        with torch.no_grad():
            for seqs, y, ipr, taxon, p_knn, max_id, has_hit in val_loader:
                hidden, attn = encoder.encode_residues(seqs)
                residue, mask = _project_residues(hidden, attn, W, max_len)
                logits, _ = hpsa(
                    residue, mask,
                    taxon=taxon.to(dev), interpro=ipr.to(dev),
                    p_knn=p_knn.to(dev), max_id=max_id.to(dev), has_hit=has_hit.to(dev),
                )
                L_h.append(logits.float().cpu().numpy())
                Ys.append(y.numpy())
        Lh = np.concatenate(L_h, 0)
        Ymat = sp.vstack([sp.csr_matrix(y) for y in Ys])
        f_h = _fmax(Lh, Ymat)
        row = {"epoch": epoch, "train_loss": train_loss, "val_fmax_hpsa": f_h,
               "sec": time.time() - t0}
        history.append(row)
        print(
            f"[lora_live] {ns} epoch {epoch}/{epochs} loss={train_loss:.4f} "
            f"val_Fmax HPSA={f_h:.4f} ({row['sec']:.0f}s)",
            flush=True,
        )
        if f_h > best_f:
            best_f, stale = f_h, 0
            # Save HPSA + LoRA adapters
            lora_dir = out_dir / "lora_adapter"
            lora_dir.mkdir(parents=True, exist_ok=True)
            encoder.model.save_pretrained(str(lora_dir))
            torch.save({
                "hpsa": hpsa.state_dict(),
                "ns": ns, "epoch": epoch, "val_fmax": f_h,
                "residue_dim": residue_dim,
                "live_lora": True,
                "lora_adapter": str(lora_dir),
            }, best_path)
            print(f"[lora_live] {ns} saved best -> {best_path}", flush=True)
        else:
            stale += 1
            if stale >= patience:
                print(f"[lora_live] {ns} early stop at epoch {epoch}", flush=True)
                break

    summary = {
        "ns": ns, "best_val_fmax": best_f, "history": history,
        "best_path": str(best_path), "live_lora": True,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    log("lora_live", f"{ns} done best_val_Fmax={best_f:.4f}")
    return summary


def run_training_live_lora(cfg, bundle, hb, model_bundle, *, device, embed_root) -> dict:
    """Entry: load residue projector from frozen embed cache, train live LoRA+HPSA."""
    W = np.load(Path(embed_root) / "residue_proj.npy").astype(np.float32)
    print(f"[lora_live] loaded residue projector {W.shape} from {embed_root}", flush=True)
    # Force peft on
    cfg = dict(cfg)
    enc = dict(cfg.get("encoder") or {})
    enc["peft"] = enc.get("peft") or "lora"
    enc["frozen"] = True  # base frozen; LoRA adapters train
    cfg["encoder"] = enc
    abl = dict(cfg.get("ablations") or {})
    abl["lora"] = True
    cfg["ablations"] = abl

    results = {}
    for ns in cfg.get("eval", {}).get("namespaces", ["MFO", "BPO", "CCO"]):
        if ns not in model_bundle["hpsa"]:
            continue
        results[ns] = train_namespace_live_lora(
            cfg, bundle, hb, model_bundle, ns, device=device, proj_W=W,
        )
    fvals = [r["best_val_fmax"] for r in results.values()]
    fw = float(np.mean(fvals)) if fvals else 0.0
    print(f"[lora_live] mean val Fmax across ns (Fw_mean)={fw:.4f}", flush=True)
    return {"per_ns": results, "fw_mean": fw, "live_lora": True}
