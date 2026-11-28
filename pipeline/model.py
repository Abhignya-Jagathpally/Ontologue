"""HiGO-R3 HPSA head + mean-pool baseline (absorbed from v2_model; STLE/ForwardHead removed from metric path) — per-term residue SDPA + InterPro + identity-conditioned kNN.

Operates on **cached** residue states (see v2_embed.py), not a live PLM forward,
so small/full training stays on the head. Faithful to HIGO_R3_DESIGN.md:

  q_t = e_t + mean_anc(e) ; α = softmax(q K^T / √d) ; v = α V
  + InterPro multi-hot channel (no learned MoE gate — GUARDRAILS)
  + λ(id)·logit(p_knn) retrieval fusion
  + C-HMCNN MCM (parent ≥ child)
  + ProtNote/TransFew GO name+definition text init for term_emb (optional)

Pooling is SDPA softmax for train/score; entmax is reserved for explain.py
(not imported here).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.label_text import build_label_embeddings, init_term_emb_from_text


def build_anc_pairs(parents: Dict[str, List[str]], vocab: List[str]) -> np.ndarray:
    idx = {t: i for i, t in enumerate(vocab)}
    pairs = []
    for t in vocab:
        i = idx[t]
        pairs.append((i, i))
        for p in parents.get(t, []):
            j = idx.get(p)
            if j is not None:
                pairs.append((i, j))  # child, ancestor
    return np.asarray(pairs, dtype=np.int64)


class HPSA(nn.Module):
    """Hierarchical Per-term Softmax Attention head (HiGO-R3)."""

    def __init__(
        self,
        n_terms: int,
        plm_dim: int,
        *,
        d: int = 256,
        n_interpro: int = 0,
        n_taxa: int = 1,
        anc_pairs: Optional[np.ndarray] = None,
        ia: Optional[np.ndarray] = None,
        dropout: float = 0.3,
        use_mcm: bool = True,
        use_taxon: bool = True,
        use_interpro: bool = True,
        knn_fusion: bool = True,
        knn_eps: float = 1e-3,
    ):
        super().__init__()
        self.n_terms = n_terms
        self.d = d
        self.knn_eps = knn_eps
        self.use_mcm = use_mcm
        self.use_interpro = use_interpro and n_interpro > 0
        self.knn_fusion = knn_fusion

        self.proj = nn.Sequential(nn.Linear(plm_dim, d), nn.LayerNorm(d), nn.Dropout(dropout))
        self.term_emb = nn.Parameter(torch.randn(n_terms, d) * 0.02)
        self.term_bias = nn.Parameter(torch.zeros(n_terms))
        self.key = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d)
        self.taxon_emb = nn.Embedding(max(n_taxa, 1), d) if use_taxon else None

        if self.use_interpro:
            self.ipr_emb = nn.Linear(n_interpro, d, bias=False)
            self.ipr_gate = nn.Parameter(torch.tensor(0.1))

        # Ancestor-mean operator A (T×T sparse).
        if anc_pairs is None:
            anc_pairs = np.stack([np.arange(n_terms), np.arange(n_terms)], 1)
        c, a = anc_pairs[:, 0], anc_pairs[:, 1]
        deg = np.bincount(c, minlength=n_terms).astype(np.float32)
        vals = 1.0 / np.maximum(deg[c], 1.0)
        A = torch.sparse_coo_tensor(
            torch.as_tensor(np.stack([c, a])), torch.as_tensor(vals), (n_terms, n_terms)
        ).coalesce()
        self.register_buffer("A", A)

        # MCM gather: for each ancestor, max over descendants (incl. self).
        # pairs (desc, anc) from anc_pairs where c is child and a is ancestor,
        # plus self.
        self_pairs = np.stack([np.arange(n_terms), np.arange(n_terms)], 1)
        # anc_pairs already has (child, ancestor); for MCM we need dst=ancestor gets max over src=descendants.
        # Also include reverse: when child points to ancestor, ancestor = max(child,...).
        pairs = np.concatenate([self_pairs, anc_pairs], 0)
        self.register_buffer("mcm_src", torch.as_tensor(pairs[:, 0], dtype=torch.long))
        self.register_buffer("mcm_dst", torch.as_tensor(pairs[:, 1], dtype=torch.long))

        if ia is not None:
            self.register_buffer("ia", torch.as_tensor(ia, dtype=torch.float32))
        else:
            self.register_buffer("ia", torch.ones(n_terms))

        # Identity-conditioned λ: softplus(a + b·max_id)
        self.knn_a = nn.Parameter(torch.tensor(0.0))
        self.knn_b = nn.Parameter(torch.tensor(0.0))

    def queries(self) -> torch.Tensor:
        q = self.term_emb
        with torch.autocast(device_type="cuda", enabled=False):
            q = q + torch.sparse.mm(self.A, self.term_emb.float())
        return q

    def mcm(self, p: torch.Tensor) -> torch.Tensor:
        src = p[:, self.mcm_src]
        out = torch.full_like(p, float("-inf"))
        return out.scatter_reduce(
            1, self.mcm_dst.expand(p.size(0), -1), src, reduce="amax", include_self=True
        )

    def forward(
        self,
        residue: torch.Tensor,          # B x L x D_plm
        res_mask: torch.Tensor,         # B x L  (1=real residue)
        *,
        taxon: Optional[torch.Tensor] = None,
        interpro: Optional[torch.Tensor] = None,  # B x n_ipr float
        p_knn: Optional[torch.Tensor] = None,     # B x T
        max_id: Optional[torch.Tensor] = None,    # B
        has_hit: Optional[torch.Tensor] = None,   # B
        return_attn: bool = False,
        term_chunk: int = 2048,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L, _ = residue.shape
        H = self.proj(residue.float())                 # B x L x d
        mask = res_mask.bool()
        K = self.key(H)
        V = H
        q = self.queries()                             # T x d
        scale = self.d ** -0.5
        ctx = self.taxon_emb(taxon) if (self.taxon_emb is not None and taxon is not None) else None

        logits_chunks = []
        attn_chunks = [] if return_attn else None
        for s in range(0, self.n_terms, term_chunk):
            qc = q[s:s + term_chunk]                   # t x d
            # scores: B x t x L
            sc = torch.einsum("td,bld->btl", qc, K) * scale
            sc = sc.masked_fill(~mask[:, None, :], -1e4)
            a = torch.softmax(sc, dim=-1)
            v = torch.einsum("btl,bld->btd", a, V)     # B x t x d
            v = self.out(v)
            if ctx is not None:
                v = v + ctx[:, None, :]
            if self.use_interpro and interpro is not None:
                ipr = torch.tanh(self.ipr_gate) * F.layer_norm(self.ipr_emb(interpro.float()), (self.d,))
                v = v + ipr[:, None, :]
            z = (F.gelu(v) * qc[None]).sum(-1) + self.term_bias[s:s + term_chunk]
            logits_chunks.append(z)
            if return_attn:
                attn_chunks.append(a.detach())
        logits = torch.cat(logits_chunks, dim=1)       # B x T

        if self.knn_fusion and p_knn is not None:
            p = p_knn.float().clamp(self.knn_eps, 1 - self.knn_eps)
            lp = torch.log(p) - torch.log1p(-p)
            mid = max_id.float() if max_id is not None else torch.zeros(B, device=logits.device)
            hit = has_hit.float() if has_hit is not None else (p_knn.sum(-1) > 0).float()
            lam = F.softplus(self.knn_a + self.knn_b * (mid / 100.0))  # (B,)
            logits = logits + (lam[:, None] * lp) * hit[:, None]

        if self.use_mcm:
            # MCM on probabilities then back to logits for BCE-with-logits training:
            # apply softplus-stable: mcm(sigmoid(z)) then logit.
            p = torch.sigmoid(logits)
            p = self.mcm(p).clamp(self.knn_eps, 1 - self.knn_eps)
            logits = torch.log(p) - torch.log1p(-p)

        attn = torch.cat(attn_chunks, dim=1) if return_attn else None
        return logits, attn


def build_hpsa(cfg: dict, bundle, ns: str, plm_dim: int) -> HPSA:
    vocab = bundle.vocab[ns]
    parents = bundle.meta.get("term_parents", {})
    anc = build_anc_pairs(parents, vocab)
    ia_vec = np.array([bundle.ia.get(t, 0.0) for t in vocab], dtype=np.float32)
    if float(ia_vec.max()) <= 0:
        ia_vec = np.ones_like(ia_vec)
    d = int(cfg["model"].get("hidden", 256))
    if d > 512:
        d = 256
    hpsa = HPSA(
        n_terms=len(vocab),
        plm_dim=plm_dim,
        d=d,
        n_interpro=len(bundle.interpro_vocab),
        n_taxa=len(bundle.taxon_vocab),
        anc_pairs=anc,
        ia=ia_vec,
        dropout=float(cfg["model"].get("dropout", 0.3)),
        use_mcm=bool(cfg["model"].get("use_mcm", True)),
        use_taxon=bool(cfg["model"].get("use_taxon", True)),
        use_interpro=bool(cfg["model"].get("use_interpro", True)),
        knn_fusion=bool(cfg["model"].get("knn_fusion", True)),
    )
    # ProtNote / TransFew / BioTranslator: GO name+definition → term queries
    if bool(cfg.get("model", {}).get("label_text", True)):
        names = bundle.meta.get("term_names", {})
        defs = bundle.meta.get("term_defs", {})
        cache_root = Path(cfg.get("data", {}).get("cache_root", "."))
        hf_cache = cfg.get("data", {}).get("cache_dir")
        enc = str(cfg.get("model", {}).get("label_text_encoder", "auto"))
        device = "cpu"
        Z, meta = build_label_embeddings(
            vocab,
            names,
            defs,
            out_dim=d,
            encoder=enc,
            cache_root=cache_root,
            hf_cache=hf_cache,
            device=device,
            text_mode=str(cfg.get("model", {}).get("label_text_mode", "name_def")),
            parents=parents,
            hierarchical=bool(cfg.get("model", {}).get("label_text_hierarchical", True)),
            hier_steps=int(cfg.get("model", {}).get("label_text_hier_steps", 1)),
        )
        init_term_emb_from_text(
            hpsa.term_emb,
            Z,
            freeze=bool(cfg.get("model", {}).get("label_text_freeze", False)),
            scale=float(cfg.get("model", {}).get("label_text_scale", 0.5)),
        )
        print(f"[model] {ns}: label_text encoder={meta.get('encoder')} "
              f"(ProtNote/TransFew component)", flush=True)
    else:
        print(f"[model] {ns}: label_text OFF — random term_emb (legacy)", flush=True)
    return hpsa


class MeanPoolBaseline(nn.Module):
    """Mandatory frozen mean-pool linear probe (GUARDRAILS discipline)."""

    def __init__(self, hidden_dim: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, vocab_size)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.linear(pooled)


class Triv3Baseline(nn.Module):
    """Frequency baseline: logit(clip train prior). Mandatory GUARDRAILS comparator."""

    def __init__(self, prior: np.ndarray):
        super().__init__()
        p = np.clip(np.asarray(prior, dtype=np.float32), 1e-4, 1 - 1e-4)
        self.register_buffer("logits", torch.from_numpy(np.log(p / (1 - p))))

    def forward(self, batch_size: int) -> torch.Tensor:
        return self.logits.unsqueeze(0).expand(batch_size, -1)


def build_model(cfg: dict, bundle, residue_dim: int, pooled_dim: int = None, namespaces=None) -> dict:
    """Headline = HPSA per namespace. Baselines = MeanPool + TRIV-3. No STLE / ForwardHead / stacker."""
    namespaces = namespaces or cfg.get("eval", {}).get("namespaces", ["MFO", "BPO", "CCO"])
    pooled_dim = pooled_dim or residue_dim
    print(f"[model] building HPSA headline for namespaces={namespaces}; "
          f"residue_dim={residue_dim} pooled_dim={pooled_dim}; "
          f"STLE/ForwardHead/learned-stacker NOT on metric path")
    heads = {}
    mean_pools = {}
    triv3 = {}
    n_train = max(len(bundle.train), 1)
    for ns in namespaces:
        if not bundle.vocab.get(ns):
            print(f"[model] skip empty vocab {ns}")
            continue
        heads[ns] = build_hpsa(cfg, bundle, ns, residue_dim)
        mean_pools[ns] = MeanPoolBaseline(pooled_dim, len(bundle.vocab[ns]))
        Ytr = bundle.labels(bundle.train, ns)
        prior = np.asarray(Ytr.mean(axis=0)).ravel()
        triv3[ns] = Triv3Baseline(prior)
        print(f"[model] {ns}: HPSA terms={heads[ns].n_terms} d={heads[ns].d} "
              f"params={sum(p.numel() for p in heads[ns].parameters()):,} "
              f"triv3_mean_prior={float(prior.mean()):.4f} (n_train={n_train})")
    return {
        "hpsa": heads,
        "mean_pool": mean_pools,
        "triv3": triv3,
        "plm_dim": residue_dim,
        "pooled_dim": pooled_dim,
        "residue_dim": residue_dim,
    }
