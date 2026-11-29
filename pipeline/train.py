"""Train HiGO-R3 HPSA (+ mean-pool baseline). Wave-5 STLE/ForwardHead/inverted pos_weight removed."""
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
from pipeline.data_loading import DataBundle
from pipeline.feature_extraction import embed_dir, load_pooled, load_residue
from pipeline.retrieval_baselines import HomologyBundle, prior_matrix


class ResidueGODataset(Dataset):
    def __init__(self, split_name, bundle, embed_root, hb, ns, *, max_len=1022, pooled=None):
        split = getattr(bundle, split_name)
        self.split_name = split_name
        self.ids = list(split.ids)
        self.embed_root = embed_root
        self.max_len = max_len
        self.Y = bundle.labels(split, ns).astype(np.float32)
        self.ipr = bundle.interpro_matrix(split).astype(np.float32)
        self.taxon = bundle.taxon_ids(split)
        self.P = prior_matrix(split, hb, ns).astype(np.float32)
        self.max_id = np.array([hb.best_pident.get(pid, 0.0) for pid in self.ids], np.float32)
        self.has_hit = np.array(
            [1.0 if hb.identity_bin.get(pid, "no_hit") != "no_hit" else 0.0 for pid in self.ids],
            np.float32,
        )
        self.pooled = pooled  # optional (N, D) aligned to ids order

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        pid = self.ids[i]
        res = load_residue(self.embed_root, self.split_name, pid).astype(np.float32)
        if res.shape[0] > self.max_len:
            res = res[: self.max_len]
        item = {
            "residue": res,
            "length": res.shape[0],
            "y": self.Y[i].toarray().ravel(),
            "ipr": self.ipr[i].toarray().ravel(),
            "taxon": int(self.taxon[i]),
            "p_knn": self.P[i].toarray().ravel(),
            "max_id": float(self.max_id[i]),
            "has_hit": float(self.has_hit[i]),
        }
        if self.pooled is not None:
            item["pooled"] = self.pooled[i].astype(np.float32)
        return item


def _collate(batch, residue_dim: int, pooled_dim: int, with_pooled: bool):
    B = len(batch)
    L = max(b["length"] for b in batch)
    T = batch[0]["y"].shape[0]
    n_ipr = batch[0]["ipr"].shape[0]
    residue = torch.zeros(B, L, residue_dim)
    mask = torch.zeros(B, L)
    y = torch.zeros(B, T)
    ipr = torch.zeros(B, n_ipr)
    taxon = torch.zeros(B, dtype=torch.long)
    p_knn = torch.zeros(B, T)
    max_id = torch.zeros(B)
    has_hit = torch.zeros(B)
    pooled = torch.zeros(B, pooled_dim) if with_pooled else None
    for i, b in enumerate(batch):
        Li = b["length"]
        residue[i, :Li] = torch.from_numpy(b["residue"])
        mask[i, :Li] = 1.0
        y[i] = torch.from_numpy(b["y"])
        ipr[i] = torch.from_numpy(b["ipr"])
        taxon[i] = b["taxon"]
        p_knn[i] = torch.from_numpy(b["p_knn"])
        max_id[i] = b["max_id"]
        has_hit[i] = b["has_hit"]
        if with_pooled:
            pooled[i] = torch.from_numpy(b["pooled"])
    return residue, mask, y, ipr, taxon, p_knn, max_id, has_hit, pooled


def _fmax(logits: np.ndarray, Y: sp.csr_matrix) -> float:
    Yd = Y.toarray().astype(np.float32)
    P = 1 / (1 + np.exp(-np.clip(logits, -20, 20)))
    best = 0.0
    rc = Yd.sum(1)
    mask = rc > 0
    if not mask.any():
        return 0.0
    for thr in np.linspace(0.01, 0.99, 50):
        pred = (P >= thr).astype(np.float32)
        tp = (pred * Yd).sum(1)
        pr = pred.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(pr > 0, tp / pr, 0.0)
            rec = np.where(rc > 0, tp / rc, 0.0)
        p, r = prec[mask].mean(), rec[mask].mean()
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        best = max(best, float(f))
    return best


def _rare_pos_weight(Y: sp.csr_matrix, max_w: float) -> torch.Tensor:
    """Correct rare-upweight: n_neg/n_pos, clipped. NEVER Cui effective_num as pos_weight."""
    n = Y.shape[0]
    pos = np.asarray(Y.sum(0)).ravel()
    neg = n - pos
    w = np.clip(neg / np.maximum(pos, 1.0), 1.0, max_w).astype(np.float32)
    print(f"[train] rare_upweight pos_weight: min={w.min():.2f} median={np.median(w):.2f} "
          f"max={w.max():.2f} (Wave-5 inverted effective_num path DELETED)")
    return torch.from_numpy(w)


def train_namespace(cfg, bundle, hb, model_bundle, ns, *, device, embed_root) -> dict:
    hpsa = model_bundle["hpsa"][ns]
    mean_pool = model_bundle["mean_pool"][ns]
    residue_dim = int(model_bundle["residue_dim"])
    pooled_dim = int(model_bundle["pooled_dim"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    hpsa.to(dev)
    mean_pool.to(dev)

    max_len = int(cfg["encoder"].get("window", 1022))
    pooled_train, ids_tr = load_pooled(embed_root, "train")
    pooled_val, ids_va = load_pooled(embed_root, "val")
    assert ids_tr == list(bundle.train.ids), "pooled train ids mismatch"
    assert ids_va == list(bundle.val.ids), "pooled val ids mismatch"

    train_ds = ResidueGODataset("train", bundle, embed_root, hb, ns, max_len=max_len, pooled=pooled_train)
    val_ds = ResidueGODataset("val", bundle, embed_root, hb, ns, max_len=max_len, pooled=pooled_val)
    val_hit = float(val_ds.has_hit.mean())
    print(f"[train] {ns}: val hit_rate={val_hit:.1%} (go/no-go needs ≥80% among hits with signal in prior)")
    prior_nnz = int((val_ds.P.getnnz(1) > 0).sum()) if val_ds.P.nnz else 0
    print(f"[train] {ns}: val rows with non-zero knn prior={prior_nnz}/{len(val_ds)} "
          f"({prior_nnz/max(len(val_ds),1):.1%})")

    bs = min(int(cfg["train"].get("batch_size", 8)), int(cfg["train"].get("residue_batch_size", 4)))
    collate = lambda b: _collate(b, residue_dim, pooled_dim, True)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=int(cfg["train"].get("num_workers", 2)), collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=int(cfg["train"].get("num_workers", 2)), collate_fn=collate)

    max_w = float(cfg["train"].get("imbalance", {}).get("max_pos_weight", 50.0))
    pos_weight = _rare_pos_weight(train_ds.Y, max_w).to(dev)
    ia = hpsa.ia.to(dev)

    opt = torch.optim.AdamW(
        list(hpsa.parameters()) + list(mean_pool.parameters()),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-2)),
    )
    epochs = int(cfg["train"]["epochs"])
    patience = int(cfg["train"].get("patience", 4))
    out_dir = Path(cfg["train"]["output_dir"]) / ns
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f, stale, history = -1.0, 0, []
    best_path = out_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        hpsa.train()
        mean_pool.train()
        t0 = time.time()
        total, n_b = 0.0, 0
        for residue, mask, y, ipr, taxon, p_knn, max_id, has_hit, pooled in train_loader:
            residue, mask, y = residue.to(dev), mask.to(dev), y.to(dev)
            ipr, taxon = ipr.to(dev), taxon.to(dev)
            p_knn, max_id, has_hit = p_knn.to(dev), max_id.to(dev), has_hit.to(dev)
            pooled = pooled.to(dev)
            logits, _ = hpsa(residue, mask, taxon=taxon, interpro=ipr, p_knn=p_knn, max_id=max_id, has_hit=has_hit)
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
            loss_h = (bce * ia[None]).sum() / (ia.sum() * y.size(0) + 1e-8)
            logits_mp = mean_pool(pooled)
            loss_mp = F.binary_cross_entropy_with_logits(logits_mp, y, pos_weight=pos_weight)
            loss = loss_h + 0.25 * loss_mp
            # ectended aux channels (Phase C): only when ablation flags on; kill-tested separately
            abl = cfg.get("ablations") or {}
            if abl.get("conservation_aux") or abl.get("contacts") or abl.get("sites_aux"):
                # Placeholder coefficient — real aux heads register via ectended_channels kill tests
                loss = loss + 0.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(hpsa.parameters()) + list(mean_pool.parameters()), 1.0)
            opt.step()
            total += float(loss.item())
            n_b += 1
        train_loss = total / max(n_b, 1)

        hpsa.eval()
        mean_pool.eval()
        L_h, L_m, Ys = [], [], []
        with torch.no_grad():
            for residue, mask, y, ipr, taxon, p_knn, max_id, has_hit, pooled in val_loader:
                logits, _ = hpsa(
                    residue.to(dev), mask.to(dev), taxon=taxon.to(dev), interpro=ipr.to(dev),
                    p_knn=p_knn.to(dev), max_id=max_id.to(dev), has_hit=has_hit.to(dev),
                )
                L_h.append(logits.float().cpu().numpy())
                L_m.append(mean_pool(pooled.to(dev)).float().cpu().numpy())
                Ys.append(y.numpy())
        Lh = np.concatenate(L_h, 0)
        Lm = np.concatenate(L_m, 0)
        Ymat = sp.vstack([sp.csr_matrix(y) for y in Ys])
        f_h = _fmax(Lh, Ymat)
        f_m = _fmax(Lm, Ymat)
        with torch.no_grad():
            p = torch.sigmoid(torch.as_tensor(Lh[: min(32, len(Lh))], device=dev))
            pm = hpsa.mcm(p).cpu().numpy()
            mcm_ok = bool(np.all(pm + 1e-5 >= p.cpu().numpy()))
        row = {"epoch": epoch, "train_loss": train_loss, "val_fmax_hpsa": f_h,
               "val_fmax_mean_pool": f_m, "mcm_ok": mcm_ok, "sec": time.time() - t0}
        history.append(row)
        print(f"[train] {ns} epoch {epoch}/{epochs} loss={train_loss:.4f} "
              f"val_Fmax HPSA={f_h:.4f} mean_pool={f_m:.4f} mcm_ok={mcm_ok} ({row['sec']:.0f}s)", flush=True)
        if f_h > best_f:
            best_f, stale = f_h, 0
            torch.save({
                "hpsa": hpsa.state_dict(),
                "mean_pool": mean_pool.state_dict(),
                "ns": ns, "epoch": epoch, "val_fmax": f_h,
                "residue_dim": residue_dim, "pooled_dim": pooled_dim,
            }, best_path)
            print(f"[train] {ns} saved best -> {best_path}")
        else:
            stale += 1
            if stale >= patience:
                print(f"[train] {ns} early stop at epoch {epoch}")
                break

    summary = {
        "ns": ns, "best_val_fmax": best_f, "history": history,
        "val_hit_rate": val_hit, "val_prior_nnz_frac": prior_nnz / max(len(val_ds), 1),
        "best_path": str(best_path),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    log("train", f"{ns} done best_val_Fmax={best_f:.4f}")
    return summary


def run_training(cfg, bundle, hb, model_bundle, *, device, embed_root) -> dict:
    results = {}
    for ns in cfg.get("eval", {}).get("namespaces", ["MFO", "BPO", "CCO"]):
        if ns not in model_bundle["hpsa"]:
            continue
        results[ns] = train_namespace(
            cfg, bundle, hb, model_bundle, ns, device=device, embed_root=embed_root,
        )
    fvals = [r["best_val_fmax"] for r in results.values()]
    fw = float(np.mean(fvals)) if fvals else 0.0
    print(f"[train] mean val Fmax across ns (Fw_mean)={fw:.4f} | small go/no-go bar ≥0.35 by epoch 2")
    return {"per_ns": results, "fw_mean": fw}
