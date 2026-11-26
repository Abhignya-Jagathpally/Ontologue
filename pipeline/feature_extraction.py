"""Extract fixed, frozen-encoder mean-pool embeddings for each split.

Flat function module (no classes) -- see pipeline/config.py and main.py for
the style this project follows. Per research_workspace/GUARDRAILS.md and
research_workspace/literature/05_architecture_novelty.md, this stage is
plain, reusable mean-pool extraction (encoder.mean_pool), not a learned
pooling/selection network -- that is explicitly 0-for-4 in this project's
history. Batched by cfg["train"]["batch_size"], printed per-batch and
per-split so a run reads as a plain chronological transcript.

Embeddings are cached to disk per split, keyed by (encoder checkpoint, LoRA
config, split content) -- at smoke scale (~200 rows) recomputing was free,
but a real run encodes the full ~120k/8.6k-row datasets through ESM2 on
every invocation otherwise, which is wasteful on a shared machine. The key
is content-derived, not a TTL, so any change to the encoder or the rows
themselves naturally misses the cache instead of silently going stale.

HISTORY / LORA OOM FIX (see research_workspace/design_notes/LORA_OOM_FIX.md):
this module used to special-case the TRAIN split whenever encoder.peft_cfg
was truthy (LoRA active): it skipped the cache and ran the WHOLE ~85k-row
split through the encoder WITHOUT torch.no_grad() and WITHOUT ever detaching
a batch's output, appending every batch's still-grad-attached pooled
embedding into one growing Python list and torch.cat-ing it at the end. That
held the full autograd graph for every previously-processed batch in memory
simultaneously for the entire split (nothing ever called .backward() during
extraction to free any of them) and OOM'd a real GPU (93GB) partway through
Stage 4 on `full_lora`, batch_size=256, max_sequence_length=1022.

It was also entirely pointless: pipeline/feature_selection.py immediately
calls `.detach().cpu().numpy()` on whatever extract_features returns for
"embeddings" before fitting PCA (severing any graph anyway), and
pipeline/train.py's joint-LoRA path (_train_joint_lora_mean_pool /
_train_sparse_term_local_head) never consumes features["train"]["embeddings"]
in the first place -- it re-tokenizes and re-runs the encoder itself, fresh,
one small mini-batch at a time, immediately following each mini-batch with
loss.backward() + optimizer.step() so that mini-batch's graph is freed before
the next one starts. The eager grad-attached extraction below was computing
a tensor nothing downstream ever needed for gradients.

So every split, including TRAIN under LoRA, now goes through the exact same
cheap `torch.no_grad()` + `.detach()` extraction path (via
_extract_split_cached) that the frozen-encoder `full` scenario already runs
safely at the same batch_size/max_sequence_length. This is safe even when
LoRA is active: `peft`'s LoRA B matrix is zero-initialized, so a no-grad
forward pass through a freshly-built (not yet trained) LoRA adapter is
numerically identical to the frozen base encoder -- and this extraction only
ever runs before any training step has touched the adapter weights. The real
gradient-attached forward pass for LoRA fine-tuning lives entirely in
pipeline/train.py now, one small mini-batch at a time.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from pipeline.config import log


def extract_features(encoder, splits: dict, cfg: dict) -> dict:
    """Mean-pool every sequence in train/val/test through `encoder`.

    Returns {"train": {"embeddings", "go_ids", "protein_ids", "sequences",
    "organisms"}, "val": {...}, "test": {...}, "hidden_dim": int}.
    "sequences" (the raw amino-acid strings) and "organisms" (the raw
    organism strings, e.g. "Homo sapiens (Human)") are always present on
    every split -- e.g. for train.py's ForwardHead SFT path, which needs raw
    sequences alongside pooled embeddings -- so downstream code never has to
    special-case which splits carry them.

    Every split -- including TRAIN when encoder.peft_cfg (LoRA) is active --
    uses the same cheap, memory-safe `torch.no_grad()` + `.detach()` + cache
    path (_extract_split_cached). See this module's docstring (LORA OOM FIX)
    for why: the real LoRA gradient path lives entirely in pipeline/train.py
    now (fresh per-mini-batch encoder forward + immediate backward), which
    never consumes this function's "embeddings" output, so eagerly computing
    a grad-attached tensor for the whole TRAIN split here was both unsafe
    (OOM) and pointless.
    """
    batch_size = int(cfg["train"]["batch_size"])
    cache_dir = cfg.get("data", {}).get("embedding_cache_dir")
    log("feature_extraction", f"extracting mean-pool features, batch_size={batch_size}, cache_dir={cache_dir}")

    features: dict = {"hidden_dim": encoder.hidden_dim}
    for split_name in ("train", "val", "test"):
        rows = splits[split_name]
        features[split_name] = _extract_split_cached(encoder, rows, split_name, batch_size, cache_dir)

    print(f"[feature_extraction] hidden_dim={encoder.hidden_dim}")
    return features


def _cache_key(encoder, rows: list) -> str:
    """Content hash of (checkpoint, peft config, every row's id+sequence).

    Any change to the encoder or the underlying rows produces a different
    key, so a stale cache is never read silently.
    """
    hasher = hashlib.sha256()
    hasher.update(encoder.checkpoint.encode())
    hasher.update(json.dumps(encoder.peft_cfg, sort_keys=True, default=str).encode())
    for row in rows:
        hasher.update((row.get("id") or "").encode())
        hasher.update(row["sequence"].encode())
    return hasher.hexdigest()[:16]


def _extract_split_cached(encoder, rows: list, split_name: str, batch_size: int, cache_dir) -> dict:
    """Load a split's embeddings from cache if a matching entry exists, else compute + save."""
    if not rows:
        return _extract_split(encoder, rows, split_name, batch_size)

    if not cache_dir:
        print(f"[feature_extraction] {split_name}: no embedding_cache_dir configured, computing fresh")
        return _extract_split(encoder, rows, split_name, batch_size)

    key = _cache_key(encoder, rows)
    cache_path = Path(cache_dir) / f"{split_name}_{key}.pt"

    if cache_path.exists():
        print(f"[feature_extraction] {split_name}: loaded cached embeddings from {cache_path}")
        cached = torch.load(cache_path)
        print(f"[feature_extraction] {split_name}: embeddings shape={tuple(cached['embeddings'].shape)} (from cache)")
        if "sequences" not in cached:
            # Backward compatibility: a cache entry written before "sequences"
            # was added to this dict's shape. The content hash (and therefore
            # the embeddings themselves) is still valid -- only the raw
            # sequence strings are missing -- so patch them in from `rows`
            # in-memory rather than forcing an expensive recompute.
            print(
                f"[feature_extraction] {split_name}: cache entry predates 'sequences' field, "
                f"backfilling from rows (embeddings unaffected)"
            )
            cached["sequences"] = [row["sequence"] for row in rows]
        if "organisms" not in cached:
            # Same backward-compatibility story as "sequences" above, for a
            # cache entry written before "organisms" was added.
            print(
                f"[feature_extraction] {split_name}: cache entry predates 'organisms' field, "
                f"backfilling from rows (embeddings unaffected)"
            )
            cached["organisms"] = [row.get("organism") for row in rows]
        return cached

    print(f"[feature_extraction] {split_name}: no cache entry at {cache_path}, computing fresh")
    result = _extract_split(encoder, rows, split_name, batch_size)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, cache_path)
    print(f"[feature_extraction] {split_name}: saved embeddings to cache at {cache_path}")
    return result


def _extract_split(encoder, rows: list, split_name: str, batch_size: int) -> dict:
    """Mean-pool one split's rows in batches, carrying go_ids/protein_ids/sequences along.

    Every batch is computed under `torch.no_grad()` and detached to CPU
    before concatenation -- safe and correct for every split, including
    TRAIN when encoder.peft_cfg (LoRA) is active (see this module's
    docstring, LORA OOM FIX): nothing downstream ever backprops into the
    encoder through this function's output, so there is no reason to keep
    a graph attached here. The real LoRA gradient path (fresh encoder
    forward + immediate backward, one small mini-batch at a time) lives in
    pipeline/train.py instead.
    """
    n_rows = len(rows)
    print(f"[feature_extraction] {split_name}: {n_rows} rows, batching at size {batch_size}")

    embedding_batches = []
    go_ids: list = []
    protein_ids: list = []
    sequences_all: list = []
    organisms_all: list = []

    n_batches = (n_rows + batch_size - 1) // batch_size if n_rows else 0
    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, n_rows)
        batch_rows = rows[start:end]
        sequences = [row["sequence"] for row in batch_rows]
        organisms = [row.get("organism") for row in batch_rows]

        with torch.no_grad():
            batch_embeddings = encoder.mean_pool(sequences)  # (batch, hidden_dim)
        embedding_batches.append(batch_embeddings.detach().cpu())

        go_ids.extend(row.get("go_ids") or [] for row in batch_rows)
        protein_ids.extend(row.get("id") or f"{split_name}_{start + i}" for i, row in enumerate(batch_rows))
        sequences_all.extend(sequences)
        organisms_all.extend(organisms)

        print(
            f"[feature_extraction] {split_name} batch {batch_idx + 1}/{n_batches}: "
            f"rows {start}:{end} -> embeddings {tuple(batch_embeddings.shape)}"
        )

    if embedding_batches:
        embeddings = torch.cat(embedding_batches, dim=0)  # (n_rows, hidden_dim)
    else:
        embeddings = torch.empty((0, encoder.hidden_dim))

    mean = embeddings.mean().item() if embeddings.numel() else float("nan")
    std = embeddings.std().item() if embeddings.numel() else float("nan")
    print(
        f"[feature_extraction] {split_name}: embeddings shape={tuple(embeddings.shape)} "
        f"mean={mean:.4f} std={std:.4f}"
    )

    return {
        "embeddings": embeddings,
        "go_ids": go_ids,
        "protein_ids": protein_ids,
        "sequences": sequences_all,
        "organisms": organisms_all,
    }
