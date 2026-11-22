"""Extract fixed, frozen-encoder mean-pool embeddings for each split.

Flat function module (no classes) -- see pipeline/config.py and main.py for
the style this project follows. Per research_workspace/GUARDRAILS.md and
research_workspace/literature/05_architecture_novelty.md, this stage is
plain, reusable mean-pool extraction (encoder.mean_pool), not a learned
pooling/selection network -- that is explicitly 0-for-4 in this project's
history. Batched by cfg["train"]["batch_size"], printed per-batch and
per-split so a run reads as a plain chronological transcript.
"""
from __future__ import annotations

import torch

from pipeline.config import log


def extract_features(encoder, splits: dict, cfg: dict) -> dict:
    """Mean-pool every sequence in train/val/test through `encoder`.

    Returns {"train": {"embeddings", "go_ids", "protein_ids"}, "val": {...},
    "test": {...}, "hidden_dim": int}.
    """
    batch_size = int(cfg["train"]["batch_size"])
    log("feature_extraction", f"extracting mean-pool features, batch_size={batch_size}")

    features: dict = {"hidden_dim": encoder.hidden_dim}
    for split_name in ("train", "val", "test"):
        rows = splits[split_name]
        features[split_name] = _extract_split(encoder, rows, split_name, batch_size)

    print(f"[feature_extraction] hidden_dim={encoder.hidden_dim}")
    return features


def _extract_split(encoder, rows: list, split_name: str, batch_size: int) -> dict:
    """Mean-pool one split's rows in batches, carrying go_ids/protein_ids along."""
    n_rows = len(rows)
    print(f"[feature_extraction] {split_name}: {n_rows} rows, batching at size {batch_size}")

    embedding_batches = []
    go_ids: list = []
    protein_ids: list = []

    n_batches = (n_rows + batch_size - 1) // batch_size if n_rows else 0
    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, n_rows)
        batch_rows = rows[start:end]
        sequences = [row["sequence"] for row in batch_rows]

        with torch.no_grad():
            batch_embeddings = encoder.mean_pool(sequences)  # (batch, hidden_dim)

        embedding_batches.append(batch_embeddings.detach().cpu())
        go_ids.extend(row.get("go_ids") or [] for row in batch_rows)
        protein_ids.extend(row.get("id") or f"{split_name}_{start + i}" for i, row in enumerate(batch_rows))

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

    return {"embeddings": embeddings, "go_ids": go_ids, "protein_ids": protein_ids}
