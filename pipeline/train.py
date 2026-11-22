"""Training stage for the Ontologue Phase I pipeline.

Stage 6 of main.py. pipeline/model.py's build_model only sees cfg/encoder/
device -- never the real splits -- so it hands back MeanPoolBaseline built
with a placeholder vocab_size, and Triv3Baseline / ReverseRetriever unfit.
This module rebuilds MeanPoolBaseline with the real training-split GO-term
vocabulary, trains it, fits Triv3Baseline and ReverseRetriever on the real
training split, and (honestly, see _forward_head_status below) skips
ForwardHead fine-tuning this wave since no raw amino-acid sequences reach
this function. Per research_workspace/GUARDRAILS.md, the point of fitting
mean_pool_baseline + triv3_baseline here on the SAME data as everything else
is so pipeline/evaluate.py can run a fair comparison -- nothing here builds
a learned gate/router of any kind.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

from pipeline.config import log
from pipeline.model import MeanPoolBaseline


def _save_json(obj: dict, path: Path) -> None:
    """Tiny inline json-dump helper -- pipeline/config.py has no save_json."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"[train] wrote {path}")


def _build_term_vocab(go_ids_list: List[List[str]]) -> List[str]:
    """Collect the distinct GO ids across the training split. Sorted
    alphabetically -- a deterministic, documented order (not frequency)."""
    distinct = set()
    for ids in go_ids_list:
        distinct.update(ids)
    return sorted(distinct)


def _term_frequency_ranking(go_ids_list: List[List[str]]) -> Dict[str, int]:
    """Count term frequency across the training split, for
    Triv3Baseline.fit(term_frequency_ranking), which expects dict[term_id, count]."""
    counts: Dict[str, int] = {}
    for ids in go_ids_list:
        for term_id in ids:
            counts[term_id] = counts.get(term_id, 0) + 1
    return counts


def _build_label_matrix(go_ids_list: List[List[str]], term_vocab: List[str]) -> torch.Tensor:
    """Multi-hot labels against term_vocab: (n, vocab_size), 1.0 where annotated."""
    term_index = {term: i for i, term in enumerate(term_vocab)}
    n = len(go_ids_list)
    vocab_size = len(term_vocab)
    labels = torch.zeros(n, vocab_size, dtype=torch.float32)  # (n, vocab_size)
    for row, ids in enumerate(go_ids_list):
        for term_id in ids:
            idx = term_index.get(term_id)
            if idx is not None:
                labels[row, idx] = 1.0
    return labels


def _train_mean_pool_baseline(mean_pool_baseline: MeanPoolBaseline, embeddings: torch.Tensor,
                               labels: torch.Tensor, cfg: dict, device) -> float:
    """Train MeanPoolBaseline with BCEWithLogitsLoss + AdamW for cfg['train']['epochs']
    epochs, batching at cfg['train']['batch_size']. Returns the final epoch's mean loss."""
    train_cfg = cfg["train"]
    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs"])
    lr = float(train_cfg["lr"])
    optimizer_name = str(train_cfg.get("optimizer", "adamw"))
    n = embeddings.shape[0]  # embeddings: (n, hidden_dim)

    log("train", f"training mean_pool_baseline: n={n}, batch_size={batch_size}, epochs={epochs}, "
                  f"lr={lr}, optimizer={optimizer_name}")

    optimizer = torch.optim.AdamW(mean_pool_baseline.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    embeddings = embeddings.to(device)
    labels = labels.to(device)

    n_batches = max(1, (n + batch_size - 1) // batch_size)
    print_interval = max(1, n_batches // 4)  # print ~4x per epoch when there are enough batches

    final_epoch_loss = float("nan")
    mean_pool_baseline.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss_sum = 0.0
        n_seen_batches = 0
        for b in range(n_batches):
            batch_idx = perm[b * batch_size: (b + 1) * batch_size]
            if batch_idx.numel() == 0:
                continue
            batch_embeddings = embeddings[batch_idx]  # (batch, hidden_dim)
            batch_labels = labels[batch_idx]           # (batch, vocab_size)

            optimizer.zero_grad()
            logits = mean_pool_baseline(batch_embeddings)  # (batch, vocab_size)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item()
            n_seen_batches += 1
            if (b + 1) % print_interval == 0 or (b + 1) == n_batches:
                log("train", f"epoch {epoch + 1}/{epochs} batch {b + 1}/{n_batches} loss={loss.item():.4f}")

        final_epoch_loss = epoch_loss_sum / max(1, n_seen_batches)
        log("train", f"epoch {epoch + 1}/{epochs} mean_pool_baseline mean loss={final_epoch_loss:.4f}")

    mean_pool_baseline.eval()
    return final_epoch_loss


def _fit_reverse_retriever(reverse_retriever, protein_ids: list, go_ids_list: List[List[str]]) -> bool:
    """Fit ReverseRetriever on the real training split.

    ReverseRetriever.fit/.retrieve (pipeline/model.py) expects records shaped
    {"sequence": str, "go_ids": list[str]} and .retrieve() returns
    record["sequence"] for the winning record. features["train"] only
    carries protein_ids + go_ids (pooled embeddings, not raw amino-acid
    sequences -- feature_extraction.py/feature_selection.py never thread
    sequences through). This is an honest reduced-information fit, the same
    pattern pipeline/auxiliary_heads.py already uses for its own missing
    per-residue-embedding input: we fit with protein_id standing in for
    "sequence", so .retrieve() returns protein_ids (real, traceable
    identifiers) instead of a fabricated amino-acid string.
    """
    print(
        "[train] LIMITATION: ReverseRetriever.fit/.retrieve expect "
        "{'sequence': str, 'go_ids': [...]} records, but features['train'] only carries "
        "protein_ids + go_ids, not raw sequences. Fitting with protein_id standing in for "
        "'sequence' -- .retrieve() will return protein_ids, not amino-acid strings. Honest "
        "reduced-information fit, not a fabricated sequence."
    )
    records = [{"sequence": pid, "go_ids": ids} for pid, ids in zip(protein_ids, go_ids_list)]
    reverse_retriever.fit(records)
    log("train", f"fit reverse_retriever on {len(records)} real training records (protein_id-keyed)")
    return True


def _forward_head_status(forward_head) -> str:
    """Honest skip: ForwardHead.build_prompts needs a raw amino-acid sequence
    string per protein (format_seq_to_go_prompt embeds the sequence as text
    in the prompt), but features['train'] only carries pooled ESM2
    embeddings + go_ids + protein_ids -- no raw sequences reach this
    function. Skip teacher-forced fine-tuning rather than fabricate prompt
    text from fake sequences; mirrors pipeline/auxiliary_heads.py's own
    honest-stub pattern for its missing per-residue-embedding input."""
    print(
        "[train] LIMITATION: ForwardHead instruction text2text fine-tuning needs raw "
        "amino-acid sequence strings (format_seq_to_go_prompt embeds the sequence as text), "
        "but features['train'] only carries pooled embeddings + go_ids + protein_ids -- no raw "
        "sequences are threaded through feature_extraction.py/feature_selection.py yet. "
        "SKIPPING ForwardHead fine-tuning this wave rather than fabricating training on fake "
        "prompt text. forward_head remains the base decoder_checkpoint, unfit."
    )
    return "skipped_needs_raw_sequences"


def run_training(model: dict, features: dict, cfg: dict, device, out_dir) -> dict:
    """Stage 6: rebuild MeanPoolBaseline with the real training-split GO-term
    vocabulary and train it, fit Triv3Baseline + ReverseRetriever on the real
    training split, and honestly skip ForwardHead fine-tuning (no raw
    sequences reach this function this wave). Returns + writes a summary dict
    to out_dir/train_result.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_split = features["train"]
    val_split = features.get("val", {}) or {}
    go_ids_list = train_split["go_ids"]
    protein_ids = train_split["protein_ids"]
    embeddings = train_split["embeddings"]  # (n, actual_dim) -- see hidden_dim note below

    # features["hidden_dim"] is the PRE-feature-selection encoder width (e.g. 480 for
    # ESM2-35M); pipeline/feature_selection.py's static PCA reduces the actual
    # embedding tensors to n_components (e.g. 67) but does not update "hidden_dim" to
    # match. Use the real tensor width so MeanPoolBaseline's input layer actually lines
    # up with what gets passed to it -- trusting the stale features["hidden_dim"] here
    # crashes with a shape mismatch.
    hidden_dim = int(embeddings.shape[-1])
    declared_hidden_dim = int(features.get("hidden_dim", hidden_dim))
    if declared_hidden_dim != hidden_dim:
        log("train", f"NOTE: features['hidden_dim']={declared_hidden_dim} is the pre-feature-selection "
                      f"encoder width; train embeddings were reduced by feature_selection.py's static PCA "
                      f"to actual_dim={hidden_dim}. Building MeanPoolBaseline with the real embedding width "
                      f"({hidden_dim}), not the stale features['hidden_dim'].")

    log("train", f"run_training: {len(protein_ids)} training rows, hidden_dim={hidden_dim}")

    # 1. Real GO-term vocabulary, alphabetical (deterministic) order.
    term_vocab = _build_term_vocab(go_ids_list)
    log("train", f"built real term_vocab from training split: size={len(term_vocab)} (sorted alphabetically)")

    # 2. Rebuild MeanPoolBaseline with the real vocab size, replace it in `model`,
    #    and store term_vocab on `model` so pipeline/evaluate.py can map logits -> term strings.
    mean_pool_baseline = MeanPoolBaseline(hidden_dim=hidden_dim, vocab_size=len(term_vocab)).to(device)
    model["mean_pool_baseline"] = mean_pool_baseline
    model["term_vocab"] = term_vocab
    log("train", f"rebuilt model['mean_pool_baseline'] with real vocab_size={len(term_vocab)}; "
                  f"stored model['term_vocab'] for pipeline/evaluate.py")

    # 3. Multi-hot label tensors + label density sanity check (train + val for monitoring).
    train_labels = _build_label_matrix(go_ids_list, term_vocab)  # (n_train, vocab_size)
    train_density = train_labels.sum(dim=1).mean().item()
    log("train", f"train label density: mean {train_density:.2f} positives/row "
                  f"(vocab_size={len(term_vocab)})")

    if val_split.get("go_ids"):
        val_labels = _build_label_matrix(val_split["go_ids"], term_vocab)  # (n_val, vocab_size)
        val_density = val_labels.sum(dim=1).mean().item()
        log("train", f"val label density (monitoring only): mean {val_density:.2f} positives/row")
    else:
        log("train", "no val['go_ids'] available -- skipping val label density check")

    # 4. Train mean_pool_baseline; checkpoint its state dict.
    final_loss = _train_mean_pool_baseline(mean_pool_baseline, embeddings, train_labels, cfg, device)
    ckpt_path = out_dir / "mean_pool_baseline.pt"
    torch.save(mean_pool_baseline.state_dict(), ckpt_path)
    log("train", f"checkpointed mean_pool_baseline to {ckpt_path}")

    # 5. Fit triv3_baseline on the real training-split term-frequency ranking.
    freq_ranking = _term_frequency_ranking(go_ids_list)
    model["triv3_baseline"].fit(freq_ranking)
    log("train", "fit triv3_baseline on real training-split term-frequency ranking")

    # 6. Fit reverse_retriever (reduced info: protein_id stands in for raw sequence, see above).
    reverse_retriever_fitted = _fit_reverse_retriever(model["reverse_retriever"], protein_ids, go_ids_list)

    # 7. forward_head: honest skip, no raw sequences reach this function this wave.
    forward_head_status = _forward_head_status(model["forward_head"])

    result = {
        "term_vocab_size": len(term_vocab),
        "mean_pool_baseline_final_loss": final_loss,
        "epochs_run": int(cfg["train"]["epochs"]),
        "n_train_rows": len(protein_ids),
        "train_label_density": train_density,
        "triv3_fitted": True,
        "reverse_retriever_fitted": reverse_retriever_fitted,
        "forward_head_status": forward_head_status,
        "checkpoint_dir": str(out_dir),
    }
    _save_json(result, out_dir / "train_result.json")
    log("train", f"run_training complete: {result}")
    return result
