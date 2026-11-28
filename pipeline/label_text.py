"""GO label text embeddings for term queries (ProtNote / TransFew / BioTranslator).

Named-algorithm component (not a full model port):
  - ProtNote: free-text GO descriptions as the label side; cache once; short+long defs
  - TransFew: BioBERT(def) label encoder instead of random GO ID vectors
  - BioTranslator: ontology-text embeddings for rare / novel terms

Used to initialize HPSA.term_emb (replacing N(0,0.02) noise). knn_sharp prior is
unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def _term_texts(
    vocab: List[str],
    names: Dict[str, str],
    defs: Dict[str, str],
    *,
    mode: str = "name_def",
) -> List[str]:
    """Build one text string per GO term (ProtNote short/long spirit)."""
    out = []
    for t in vocab:
        name = (names.get(t) or "").strip()
        definition = (defs.get(t) or "").strip()
        if mode == "name":
            text = name or t
        elif mode == "def":
            text = definition or name or t
        else:  # name_def
            if name and definition:
                text = f"{name}: {definition}"
            else:
                text = name or definition or t
        # E5 passage prefix when using e5 encoder (applied later)
        out.append(text)
    return out


def _cache_path(cache_root: Path, key: str) -> Path:
    return cache_root / "label_text" / f"{key}.npy"


def _hash_key(vocab: List[str], encoder: str, out_dim: int, mode: str) -> str:
    h = hashlib.sha1()
    h.update(encoder.encode())
    h.update(str(out_dim).encode())
    h.update(mode.encode())
    h.update("\n".join(vocab).encode())
    return h.hexdigest()[:16]


def encode_tfidf_svd(texts: List[str], out_dim: int, seed: int = 42) -> np.ndarray:
    """Offline text fallback: character n-gram TF-IDF → TruncatedSVD → L2.

    Still definition-conditioned (not random IDs). Used when E5 is unavailable.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    print(f"[label_text] TF-IDF+SVD encoder n={len(texts)} out_dim={out_dim}", flush=True)
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        max_features=100_000,
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    k = min(out_dim, max(2, X.shape[0] - 1), X.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, random_state=seed)
    Z = svd.fit_transform(X).astype(np.float32)
    if k < out_dim:
        pad = np.zeros((Z.shape[0], out_dim - k), dtype=np.float32)
        Z = np.concatenate([Z, pad], axis=1)
    norms = np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-8)
    Z = Z / norms
    print(f"[label_text] TF-IDF vocab={len(vec.vocabulary_)} "
          f"explained_var_sum={float(svd.explained_variance_ratio_.sum()):.3f}", flush=True)
    return Z


def encode_e5(
    texts: List[str],
    out_dim: int,
    *,
    model_id: str = "intfloat/e5-base-v2",
    cache_dir: Optional[str] = None,
    batch_size: int = 64,
    device: str = "cpu",
) -> np.ndarray:
    """ProtNote-style sentence embeddings (E5), then linear project to out_dim."""
    from transformers import AutoModel, AutoTokenizer

    print(f"[label_text] E5 encoder={model_id} n={len(texts)} device={device}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModel.from_pretrained(model_id, cache_dir=cache_dir)
    model.to(device)
    model.eval()

    # E5 expects "passage: ..." for documents / labels
    prefixed = [f"passage: {t}" for t in texts]
    chunks = []
    with torch.no_grad():
        for i in range(0, len(prefixed), batch_size):
            batch = prefixed[i:i + batch_size]
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            # mean pool with attention mask
            last = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (last * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
            chunks.append(pooled.cpu().numpy())
            if (i // batch_size) % 20 == 0:
                print(f"[label_text] E5 encoded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    Z = np.concatenate(chunks, axis=0).astype(np.float32)
    # Deterministic projection to HPSA d (fixed seed) — like a frozen adapter
    rng = np.random.RandomState(0)
    W = rng.randn(Z.shape[1], out_dim).astype(np.float32) / np.sqrt(Z.shape[1])
    Y = Z @ W
    norms = np.linalg.norm(Y, axis=1, keepdims=True).clip(min=1e-8)
    Y = Y / norms
    print(f"[label_text] E5 done shape={Y.shape}", flush=True)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return Y


def stargo_hierarchical_mix(
    Z: np.ndarray,
    vocab: List[str],
    parents: Dict[str, List[str]],
    *,
    steps: int = 1,
) -> np.ndarray:
    """STAR-GO-lite: integrate term text emb with ancestors (general→specific prior).

    STAR-GO (Akça et al., Bioinformatics 2026) hierarchically integrates ontology
    semantics. We already feed ancestor-mean into HPSA queries via sparse A;
    this mixes the *text* embeddings once so Ψ itself is hierarchy-aware before
    init — bake-off arm vs flat ProtNote text.
    """
    idx = {t: i for i, t in enumerate(vocab)}
    Z = Z.astype(np.float32).copy()
    for _ in range(max(1, steps)):
        acc = Z.copy()
        counts = np.ones(len(vocab), dtype=np.float32)
        for t in vocab:
            i = idx[t]
            for p in parents.get(t, []):
                j = idx.get(p)
                if j is None:
                    continue
                acc[i] += Z[j]
                counts[i] += 1.0
        Z = acc / counts[:, None]
    norms = np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-8)
    Z = Z / norms
    print(f"[label_text] STAR-GO-lite hierarchical mix steps={steps}", flush=True)
    return Z


def build_label_embeddings(
    vocab: List[str],
    names: Dict[str, str],
    defs: Dict[str, str],
    *,
    out_dim: int,
    encoder: str = "auto",
    cache_root: Optional[Path] = None,
    hf_cache: Optional[str] = None,
    device: str = "cpu",
    text_mode: str = "name_def",
    parents: Optional[Dict[str, List[str]]] = None,
    hierarchical: bool = True,
    hier_steps: int = 1,
) -> Tuple[np.ndarray, dict]:
    """Return (n_terms × out_dim) float32 embeddings + meta."""
    texts = _term_texts(vocab, names, defs, mode=text_mode)
    n_empty = sum(1 for t in texts if t.startswith("GO:"))
    print(f"[label_text] vocab={len(vocab)} text_mode={text_mode} "
          f"emptyish(name+def missing)≈{n_empty} hierarchical={hierarchical}", flush=True)

    hier_tag = f"h{hier_steps}" if hierarchical else "flat"
    key = _hash_key(vocab, f"{encoder}_{hier_tag}", out_dim, text_mode)
    if cache_root is not None:
        path = _cache_path(Path(cache_root), f"{encoder}_{hier_tag}_{out_dim}_{key}")
        if path.exists():
            Z = np.load(path)
            print(f"[label_text] loaded cache {path} shape={Z.shape}", flush=True)
            return Z, {"encoder": encoder, "cache": str(path), "out_dim": out_dim,
                       "hierarchical": hierarchical}

    enc = encoder
    Z: Optional[np.ndarray] = None
    if enc in ("auto", "e5"):
        try:
            Z = encode_e5(texts, out_dim, cache_dir=hf_cache, device=device)
            enc = "e5"
        except Exception as e:
            print(f"[label_text] E5 unavailable ({type(e).__name__}: {e}); "
                  f"falling back to TF-IDF+SVD (still uses GO name+definition)", flush=True)
            Z = None
            enc = "tfidf"
    if Z is None:
        Z = encode_tfidf_svd(texts, out_dim)
        enc = "tfidf"

    if hierarchical and parents:
        Z = stargo_hierarchical_mix(Z, vocab, parents, steps=hier_steps)

    meta = {
        "encoder": enc,
        "out_dim": out_dim,
        "n_terms": len(vocab),
        "text_mode": text_mode,
        "hierarchical": bool(hierarchical and parents),
        "hier_steps": hier_steps if hierarchical else 0,
        "source_algorithms": ["ProtNote", "TransFew", "BioTranslator", "STAR-GO-lite"],
        "novelty_note": "semantic GO queries + optional DAG mix — composition novelty, not full STAR-GO port",
    }
    if cache_root is not None:
        path = _cache_path(Path(cache_root), f"{enc}_{hier_tag}_{out_dim}_{key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, Z)
        meta_path = path.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[label_text] wrote {path}", flush=True)
        meta["cache"] = str(path)
    return Z, meta


def init_term_emb_from_text(
    term_emb: nn.Parameter,
    Z: np.ndarray,
    *,
    freeze: bool = False,
    scale: float = 0.5,
) -> None:
    """Copy text embeddings into HPSA.term_emb (TransFew/ProtNote init)."""
    if Z.shape != term_emb.shape:
        raise ValueError(f"label_text shape {Z.shape} != term_emb {tuple(term_emb.shape)}")
    with torch.no_grad():
        term_emb.copy_(torch.from_numpy(Z.astype(np.float32)) * scale)
    if freeze:
        term_emb.requires_grad = False
        print(f"[label_text] term_emb FROZEN from text (scale={scale})", flush=True)
    else:
        print(f"[label_text] term_emb initialized from text, trainable (scale={scale})", flush=True)
