"""Training stage for the Ontologue Phase I pipeline.

Stage 6 of main.py. pipeline/model.py's build_model only sees cfg/encoder/
device -- never the real splits -- so it hands back MeanPoolBaseline built
with a placeholder vocab_size, and Triv3Baseline / ReverseRetriever unfit.
This module rebuilds MeanPoolBaseline with the real training-split GO-term
vocabulary and trains it (jointly with the LoRA-adapted encoder, via
_train_joint_lora_mean_pool, whenever encoder.peft_cfg is set AND raw
sequences are available this run -- otherwise against the static
frozen-encoder embeddings, as before), fits Triv3Baseline and
ReverseRetriever on the real training split, and runs real ForwardHead SFT
(_sft_forward_head) whenever features["train"]["sequences"] is present --
honestly falling back to the old skip (_forward_head_status) otherwise,
since a separate feature_extraction.py agent owns whether raw amino-acid
sequences reach this function. Per research_workspace/GUARDRAILS.md, the
point of fitting mean_pool_baseline + triv3_baseline here on the SAME data
as everything else is so pipeline/evaluate.py can run a fair comparison --
nothing here builds a learned gate/router of any kind. Imbalance-aware loss
selection (_build_loss) is shared across every classification loss built in
this file, per goal.md's "address imbalance through the training objective."
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from pipeline.config import log
from pipeline.model import MeanPoolBaseline, SparseTermLocalHead, TaxonEmbedding

# Default mini-batch size for the two training loops that run the ESM2
# encoder itself with gradients enabled (_train_joint_lora_mean_pool,
# _train_sparse_term_local_head) -- see research_workspace/design_notes/
# LORA_OOM_FIX.md. These loops do a fresh tokenize -> encoder forward (LoRA
# adapters active, grad enabled) -> loss -> backward -> optimizer.step() per
# mini-batch, so at most ONE mini-batch's activation graph is ever retained
# at a time. That graph is still real GPU memory though, and
# cfg["train"]["batch_size"] (256, tuned for the cheap frozen-embedding
# linear-probe path) is far too large to reuse here directly.
#
# Back-of-envelope for ESM2-t12-35M (hidden=480, 12 layers, 20 heads,
# intermediate_size=1920) at max_sequence_length=1022, fp32, naive (non-flash)
# attention-matrix accounting:
#   attention probs:   20 heads * 1022^2 positions * 4 bytes * 12 layers
#                       ~= 0.94 GB per sequence in the batch
#   FFN activations:   1022 * 1920 * 4 bytes * 12 layers
#                       ~= 0.09 GB per sequence in the batch
#   => roughly ~1.0 GB of retained forward-activation memory per sequence at
#      the FULL 1022-token cap (most real sequences are much shorter, so this
#      is a conservative/worst-case per-sequence figure).
# A mini-batch of 16 sequences all near the cap is therefore ~16 GB of
# retained activations -- comfortably inside a single H100's 93GB with large
# headroom left over for model weights, optimizer state, CUDA allocator
# overhead, and fragmentation, not right at the edge. 8 or 32 would also
# work; 16 is a deliberately conservative middle choice.
DEFAULT_LORA_MICRO_BATCH_SIZE = 16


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


def _build_organism_vocab(organisms: List[Optional[str]]) -> Tuple[List[str], Dict[str, int]]:
    """Collect the distinct non-null organism strings across the training
    split (features["train"]["organisms"], raw strings like "Homo sapiens
    (Human)"), analogous to _build_term_vocab above but for TaxonEmbedding
    (pipeline/model.py) rather than the GO-term vocab. Sorted alphabetically
    -- same deterministic-order convention as the GO-term vocab.

    Index 0 is reserved for TaxonEmbedding.UNKNOWN_TAXON_ID (any None/missing
    organism value) per that class's documented contract, so the returned
    organism_vocab[0] is a placeholder entry (never a real organism string)
    and organism_vocab[i] for i>=1 is the i-th distinct organism --
    len(organism_vocab) is therefore directly usable as TaxonEmbedding's
    n_taxa, exactly as instructed.
    """
    distinct = sorted({org for org in organisms if org})
    organism_vocab: List[str] = ["<unknown>"] + distinct
    organism_to_idx: Dict[str, int] = {org: i + 1 for i, org in enumerate(distinct)}
    return organism_vocab, organism_to_idx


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


def _build_loss(cfg: dict, class_weights_path: Optional[str], device, term_vocab: list) -> nn.Module:
    """Build the classification loss per cfg['train']['imbalance']['method'],
    used everywhere a classification loss is constructed in this file (both
    _train_mean_pool_baseline and the new _train_joint_lora_mean_pool /
    _train_sparse_term_local_head below) so every comparison stays
    loss-matched. Per goal.md, imbalance is addressed through the training
    objective, not by switching which metric gets reported.

    "none" (default, unset) -> plain BCEWithLogitsLoss, identical to this
    file's behavior before this helper existed.
    "inverse_freq" / "class_balanced" -> BCEWithLogitsLoss(pos_weight=...)
    built from pipeline/data_balance.py's class_weights.npz (keys
    "inverse_freq" / "effective_num"). class_weights.npz is computed from a
    DIFFERENT intermediate object (pipeline/data_balance.py's own view of
    splits["train"], before feature extraction) than `term_vocab` (built by
    this file's _build_term_vocab from features["train"]["go_ids"], post
    feature extraction) -- the two vocabularies are expected to match, but
    if feature extraction ever drops a row data_balance.py never saw, a
    purely positional pos_weight[i] would silently score against the WRONG
    GO term. class_weights.npz also stores its own "term_vocab" array; this
    function checks it against `term_vocab` and only trusts the positional
    lookup if the two are exactly equal (same length, same order). If they
    differ, it remaps by GO-term NAME instead (default weight 1.0 for any
    term in `term_vocab` missing from the stored vocab), with a loud WARNING
    naming how many terms needed the default.
    "focal" -> pipeline.losses.BinaryFocalLoss(gamma=...).
    """
    imbalance_cfg = cfg["train"].get("imbalance", {}) or {}
    method = str(imbalance_cfg.get("method", "none"))

    if method == "none":
        log("train", "_build_loss: imbalance method='none' -> plain BCEWithLogitsLoss")
        return nn.BCEWithLogitsLoss()

    if method in ("inverse_freq", "class_balanced"):
        if not class_weights_path or not Path(class_weights_path).exists():
            print(
                f"[train] WARNING: imbalance method={method!r} requested but class_weights_path="
                f"{class_weights_path!r} does not exist -- falling back to plain BCEWithLogitsLoss "
                f"rather than crash. Run pipeline/data_balance.py first (it writes class_weights.npz "
                f"to cfg['train']['output_dir']) to get real per-term weights."
            )
            return nn.BCEWithLogitsLoss()
        weights = np.load(class_weights_path, allow_pickle=True)
        key = "inverse_freq" if method == "inverse_freq" else "effective_num"
        raw_weights = weights[key]

        if "term_vocab" not in weights.files:
            print(
                f"[train] WARNING: {class_weights_path} has no stored 'term_vocab' array -- cannot "
                f"verify this run's term_vocab (size={len(term_vocab)}) lines up with it positionally. "
                f"Using the stored weights positionally anyway (no safety check possible)."
            )
            pos_weight_arr = raw_weights
        else:
            stored_vocab = list(weights["term_vocab"])
            if len(stored_vocab) == len(term_vocab) and stored_vocab == list(term_vocab):
                pos_weight_arr = raw_weights
            else:
                stored_index = {term: i for i, term in enumerate(stored_vocab)}
                pos_weight_arr = np.ones(len(term_vocab), dtype=np.float64)
                n_missing = 0
                for i, term in enumerate(term_vocab):
                    j = stored_index.get(term)
                    if j is not None:
                        pos_weight_arr[i] = raw_weights[j]
                    else:
                        n_missing += 1
                print(
                    f"[train] WARNING: class_weights.npz's stored term_vocab (size={len(stored_vocab)}) "
                    f"does NOT match this run's term_vocab (size={len(term_vocab)}) -- remapped "
                    f"class weights by GO-term NAME instead of trusting positional alignment; "
                    f"{n_missing}/{len(term_vocab)} terms were missing from the stored vocab and got "
                    f"the default weight 1.0"
                )

        pos_weight = torch.tensor(pos_weight_arr, dtype=torch.float32, device=device)  # (vocab_size,)
        log("train", f"_build_loss: imbalance method={method!r} -> BCEWithLogitsLoss(pos_weight from "
                      f"{class_weights_path}['{key}'], shape={tuple(pos_weight.shape)})")
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if method == "focal":
        from pipeline.losses import BinaryFocalLoss
        gamma = float(imbalance_cfg.get("gamma", 2.0))
        log("train", f"_build_loss: imbalance method='focal' -> BinaryFocalLoss(gamma={gamma})")
        return BinaryFocalLoss(gamma=gamma)

    raise ValueError(f"[train] unknown cfg['train']['imbalance']['method']={method!r}")


def _train_mean_pool_baseline(mean_pool_baseline: MeanPoolBaseline, embeddings: torch.Tensor,
                               labels: torch.Tensor, cfg: dict, device, term_vocab: List[str],
                               class_weights_path: Optional[str] = None,
                               taxon_ids: Optional[torch.Tensor] = None) -> float:
    """Train MeanPoolBaseline with _build_loss(cfg, ...) + AdamW for
    cfg['train']['epochs'] epochs, batching at cfg['train']['batch_size'].
    Returns the final epoch's mean loss.

    taxon_ids, when given, is a (n,) LongTensor of real training-split
    organism ids (same row order as `embeddings`, via run_training's
    _build_organism_vocab lookup) -- sliced per batch alongside embeddings/
    labels and passed into mean_pool_baseline's forward so TaxonEmbedding's
    output actually reaches the model, not just gets built and discarded.
    None (the old behavior) when mean_pool_baseline has no taxon_embedding
    wired, or organisms were not available this run."""
    train_cfg = cfg["train"]
    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs"])
    lr = float(train_cfg["lr"])
    optimizer_name = str(train_cfg.get("optimizer", "adamw"))
    n = embeddings.shape[0]  # embeddings: (n, hidden_dim)

    log("train", f"training mean_pool_baseline: n={n}, batch_size={batch_size}, epochs={epochs}, "
                  f"lr={lr}, optimizer={optimizer_name}, taxon_ids={'provided' if taxon_ids is not None else 'none'}")

    optimizer = torch.optim.AdamW(mean_pool_baseline.parameters(), lr=lr)
    loss_fn = _build_loss(cfg, class_weights_path, device, term_vocab)

    embeddings = embeddings.to(device)
    labels = labels.to(device)
    if taxon_ids is not None:
        taxon_ids = taxon_ids.to(device)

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
            batch_taxon_ids = taxon_ids[batch_idx] if taxon_ids is not None else None  # (batch,)

            optimizer.zero_grad()
            logits = mean_pool_baseline(batch_embeddings, taxon_ids=batch_taxon_ids)  # (batch, vocab_size)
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


def _train_joint_lora_mean_pool(encoder, mean_pool_baseline: MeanPoolBaseline, train_rows: List[dict],
                                 cfg: dict, device, class_weights_path: Optional[str] = None,
                                 organism_to_idx: Optional[Dict[str, int]] = None) -> dict:
    """Joint LoRA-encoder + mean_pool_baseline fine-tuning, used only when
    encoder.peft_cfg is truthy (LoRA active) AND raw sequences are available
    this run. Per batch: re-tokenize+forward sequences through
    encoder.mean_pool(sequences, grad_enabled=True) WITH gradients -- training
    on the old static (frozen-pass) embeddings while LoRA gradients update the
    encoder underneath them would be a split-brain setup, so this path
    re-derives pooled embeddings every batch instead of reusing
    features['train']['embeddings'].

    train_rows: list of {"sequence": str, "go_ids": list[str], "organism":
    Optional[str]} (raw sequences + labels + organism -- NOT the precomputed
    static embeddings _train_mean_pool_baseline uses).

    organism_to_idx: run_training's real training-split organism->index
    mapping (from _build_organism_vocab), used to convert each row's raw
    organism string to the int id mean_pool_baseline's wired TaxonEmbedding
    expects. None (default) when organisms were not available this run --
    then no taxon_ids are passed into mean_pool_baseline's forward.

    Deliberately NOT train_cfg["batch_size"] (256, tuned for the cheap
    frozen-embedding linear-probe path): every mini-batch here runs a real
    ESM2 forward pass WITH gradients enabled (LoRA-adapted encoder), so its
    activation graph is retained in GPU memory until this loop's own
    loss.backward() below -- at batch=256/max_sequence_length=1022 that OOM'd
    a real 93GB GPU (see research_workspace/design_notes/LORA_OOM_FIX.md).
    Uses train_cfg["lora_micro_batch_size"] (default
    DEFAULT_LORA_MICRO_BATCH_SIZE, see this module's top) instead.

    Returns {"status", "epoch_losses", "trainable_param_count"}.
    """
    train_cfg = cfg["train"]
    batch_size = int(train_cfg.get("lora_micro_batch_size", DEFAULT_LORA_MICRO_BATCH_SIZE))
    epochs = int(train_cfg["epochs"])
    encoder_lr = float(train_cfg.get("encoder_lr", 1e-4))
    lr = float(train_cfg["lr"])
    n = len(train_rows)

    go_ids_list = [row["go_ids"] for row in train_rows]
    sequences = [row["sequence"] for row in train_rows]
    term_vocab = _build_term_vocab(go_ids_list)
    labels = _build_label_matrix(go_ids_list, term_vocab).to(device)  # (n, vocab_size)

    taxon_ids_full: Optional[torch.Tensor] = None
    if organism_to_idx is not None:
        organisms = [row.get("organism") for row in train_rows]
        taxon_ids_full = torch.tensor(
            [organism_to_idx.get(org, 0) for org in organisms], dtype=torch.long, device=device
        )  # (n,)

    log("train", f"_train_joint_lora_mean_pool: n={n}, lora_micro_batch_size={batch_size} "
                  f"(NOT train.batch_size -- see this function's docstring), epochs={epochs}, "
                  f"encoder_lr={encoder_lr}, mean_pool_lr={lr}, vocab_size={len(term_vocab)}, "
                  f"taxon_ids={'provided' if taxon_ids_full is not None else 'none'}")

    encoder_params = [p for p in encoder.model.parameters() if p.requires_grad]
    param_groups = [
        {"params": encoder_params, "lr": encoder_lr},
        {"params": list(mean_pool_baseline.parameters()), "lr": lr},
    ]
    optimizer = torch.optim.AdamW(param_groups)
    loss_fn = _build_loss(cfg, class_weights_path, device, term_vocab)

    trainable_param_count = sum(p.numel() for group in param_groups for p in group["params"])
    log("train", f"_train_joint_lora_mean_pool: trainable_param_count={trainable_param_count:,} "
                  f"(encoder LoRA params + mean_pool_baseline)")

    n_batches = max(1, (n + batch_size - 1) // batch_size)
    print_interval = max(1, n_batches // 4)

    epoch_losses: List[float] = []
    mean_pool_baseline.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss_sum = 0.0
        n_seen_batches = 0
        for b in range(n_batches):
            batch_idx = perm[b * batch_size: (b + 1) * batch_size]
            if batch_idx.numel() == 0:
                continue
            idx_list = batch_idx.tolist()
            batch_sequences = [sequences[i] for i in idx_list]
            batch_labels = labels[batch_idx]  # (batch, vocab_size)
            batch_taxon_ids = taxon_ids_full[batch_idx] if taxon_ids_full is not None else None  # (batch,)

            optimizer.zero_grad()
            pooled = encoder.mean_pool(batch_sequences, grad_enabled=True)  # (batch, hidden_dim)
            logits = mean_pool_baseline(pooled, taxon_ids=batch_taxon_ids)  # (batch, vocab_size)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item()
            n_seen_batches += 1
            if (b + 1) % print_interval == 0 or (b + 1) == n_batches:
                log("train", f"[joint-lora] epoch {epoch + 1}/{epochs} batch {b + 1}/{n_batches} "
                              f"loss={loss.item():.4f}")

        mean_epoch_loss = epoch_loss_sum / max(1, n_seen_batches)
        epoch_losses.append(mean_epoch_loss)
        log("train", f"[joint-lora] epoch {epoch + 1}/{epochs} mean loss={mean_epoch_loss:.4f}")

    mean_pool_baseline.eval()
    return {
        "status": "joint_lora_complete",
        "epoch_losses": epoch_losses,
        "trainable_param_count": trainable_param_count,
    }


def _train_sparse_term_local_head(encoder, head, train_rows: List[dict], cfg: dict, device,
                                   class_weights_path: Optional[str] = None) -> dict:
    """Analogous to _train_joint_lora_mean_pool above, but for
    SparseTermLocalHead (pipeline/model.py, "STLE") over per-residue hidden
    states instead of pooled embeddings. Called from run_training whenever
    encoder.peft_cfg is set AND raw sequences are available (same condition
    as the joint-LoRA mean-pool path) -- STLE needs per-residue gradients
    through a LoRA-adapted encoder the same way joint-LoRA does. Caller must
    ensure `head.n_terms` matches the
    term_vocab used to build its labels (same alphabetical _build_term_vocab
    convention as everywhere else in this file).

    train_rows: list of {"sequence": str, "go_ids": list[str]}.

    Deliberately NOT train_cfg["batch_size"] -- same reasoning as
    _train_joint_lora_mean_pool above (see this module's
    DEFAULT_LORA_MICRO_BATCH_SIZE comment and
    research_workspace/design_notes/LORA_OOM_FIX.md): this loop also runs a
    real gradient-enabled ESM2 forward pass per mini-batch (via
    encoder.encode_residues), and additionally keeps the FULL per-residue
    hidden-state tensor (batch, seq_len, hidden_dim) alive for `head`'s own
    forward on top of it, so it is at least as memory-hungry per row as the
    joint-lora-mean-pool path above. Uses the same
    train_cfg["lora_micro_batch_size"] config key.

    Returns {"status", "epoch_losses", "trainable_param_count"}.
    """
    train_cfg = cfg["train"]
    batch_size = int(train_cfg.get("lora_micro_batch_size", DEFAULT_LORA_MICRO_BATCH_SIZE))
    epochs = int(train_cfg["epochs"])
    encoder_lr = float(train_cfg.get("encoder_lr", 1e-4))
    lr = float(train_cfg["lr"])
    n = len(train_rows)

    go_ids_list = [row["go_ids"] for row in train_rows]
    sequences = [row["sequence"] for row in train_rows]
    term_vocab = _build_term_vocab(go_ids_list)
    labels = _build_label_matrix(go_ids_list, term_vocab).to(device)  # (n, vocab_size)

    log("train", f"_train_sparse_term_local_head: n={n}, lora_micro_batch_size={batch_size} "
                  f"(NOT train.batch_size -- see this function's docstring), epochs={epochs}, "
                  f"encoder_lr={encoder_lr}, head_lr={lr}, vocab_size={len(term_vocab)}")

    encoder_params = [p for p in encoder.model.parameters() if p.requires_grad]
    param_groups = [
        {"params": encoder_params, "lr": encoder_lr},
        {"params": list(head.parameters()), "lr": lr},
    ]
    optimizer = torch.optim.AdamW(param_groups)
    loss_fn = _build_loss(cfg, class_weights_path, device, term_vocab)

    trainable_param_count = sum(p.numel() for group in param_groups for p in group["params"])
    log("train", f"_train_sparse_term_local_head: trainable_param_count={trainable_param_count:,} "
                  f"(encoder LoRA params + SparseTermLocalHead)")

    n_batches = max(1, (n + batch_size - 1) // batch_size)
    print_interval = max(1, n_batches // 4)

    epoch_losses: List[float] = []
    head.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss_sum = 0.0
        n_seen_batches = 0
        for b in range(n_batches):
            batch_idx = perm[b * batch_size: (b + 1) * batch_size]
            if batch_idx.numel() == 0:
                continue
            idx_list = batch_idx.tolist()
            batch_sequences = [sequences[i] for i in idx_list]
            batch_labels = labels[batch_idx]  # (batch, vocab_size)

            optimizer.zero_grad()
            hidden, mask = encoder.encode_residues(batch_sequences)  # (batch, seq_len, hidden_dim), (batch, seq_len)
            logits = head(hidden, mask)  # (batch, vocab_size)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item()
            n_seen_batches += 1
            if (b + 1) % print_interval == 0 or (b + 1) == n_batches:
                log("train", f"[stle] epoch {epoch + 1}/{epochs} batch {b + 1}/{n_batches} "
                              f"loss={loss.item():.4f}")

        mean_epoch_loss = epoch_loss_sum / max(1, n_seen_batches)
        epoch_losses.append(mean_epoch_loss)
        log("train", f"[stle] epoch {epoch + 1}/{epochs} mean loss={mean_epoch_loss:.4f}")

    head.eval()
    return {
        "status": "stle_training_complete",
        "epoch_losses": epoch_losses,
        "trainable_param_count": trainable_param_count,
    }


def _fit_reverse_retriever(reverse_retriever, protein_ids: list, sequences: Optional[List[str]],
                            go_ids_list: List[List[str]]) -> bool:
    """Fit ReverseRetriever on the real training split.

    ReverseRetriever.fit/.retrieve (pipeline/model.py) expects records shaped
    {"sequence": str, "go_ids": list[str]} and .retrieve() returns
    record["sequence"] for the winning record. Real amino-acid sequences are
    now threaded through as features["train"]["sequences"] (confirmed this
    session: run_training already reads train_split.get("sequences") above
    for the joint-LoRA/STLE gates), so this fits with the genuine sequence
    string per row -- .retrieve() now returns real amino-acid strings, not a
    protein_id stand-in.

    Falls back to the old protein_id-keyed fit (loudly, not silently) only if
    features["train"]["sequences"] is missing/empty on some run, matching
    this file's honest-skip convention elsewhere (e.g. _forward_head_status).
    """
    if sequences:
        records = [{"sequence": seq, "go_ids": ids} for seq, ids in zip(sequences, go_ids_list)]
        reverse_retriever.fit(records)
        log("train", f"fit reverse_retriever on {len(records)} real training records "
                      f"(real amino-acid sequences now threaded through, not protein_id placeholders)")
        return True

    print(
        "[train] WARNING: features['train']['sequences'] is missing/empty this run -- falling back "
        "to the old protein_id-keyed fit (protein_id standing in for 'sequence') rather than "
        "crashing. .retrieve() will return protein_ids, not amino-acid strings, until sequences "
        "are available."
    )
    records = [{"sequence": pid, "go_ids": ids} for pid, ids in zip(protein_ids, go_ids_list)]
    reverse_retriever.fit(records)
    log("train", f"fit reverse_retriever on {len(records)} training records (protein_id-keyed fallback)")
    return True


def _sft_forward_head(forward_head, sequences: List[str], go_ids_list: List[List[str]],
                       cfg: dict, device, retrieved_context_list: Optional[List[Optional[list]]] = None) -> dict:
    """Real teacher-forced seq2seq SFT for ForwardHead, used once raw
    sequences are actually available (features['train']['sequences']).
    Prompts come from forward_head.build_prompts (pipeline/model.py);
    targets are a plain ", ".join(sorted(go_ids)) string per row -- the only
    field the data actually supports, NOT a fabricated natural-language
    description. Standard HF seq2seq cross-entropy via forward_head.model(...).loss,
    with pad positions in the target labels set to -100 (ignored by the loss).

    Returns {"status", "final_loss", "epochs_run"}; status is always prefixed
    "sft_complete:" (a later wave's gate in main.py/pipeline/alignment.py checks
    status.startswith("sft_complete")).
    """
    train_cfg = cfg["train"]
    # Deliberately NOT train_cfg["batch_size"] (256, tuned for the cheap
    # mean-pool linear head): format_seq_to_go_prompt embeds the FULL
    # amino-acid sequence as text (prompts observed up to ~1100+ characters
    # in a real run), and the two tokenizer calls below had no explicit
    # max_length -- `truncation=True` alone is a no-op against T5's
    # effectively-unbounded default model_max_length, so a batch of 256 such
    # prompts previously tokenized to thousands of unbounded tokens and blew
    # through 90GB of GPU memory in cross-attention activations on the very
    # first batch (confirmed live: CUDA OOM in forward_head.model(...)'s
    # decoder dropout). Fixed here with an explicit, bounded max_length on
    # both tokenizer calls below AND a dedicated, much smaller batch size.
    batch_size = int(train_cfg.get("forward_head_batch_size", 16))
    epochs = int(train_cfg["epochs"])
    lr = float(train_cfg.get("forward_head_lr", 5e-5))
    prompt_max_length = int(train_cfg.get("forward_head_prompt_max_length", 512))
    target_max_length = int(train_cfg.get("forward_head_target_max_length", 64))
    n = len(sequences)

    prompts = forward_head.build_prompts(sequences, retrieved_context_list=retrieved_context_list)
    targets = [", ".join(sorted(set(ids))) for ids in go_ids_list]

    log("train", f"_sft_forward_head: n={n}, batch_size={batch_size}, epochs={epochs}, lr={lr}, "
                  f"prompt_max_length={prompt_max_length}, target_max_length={target_max_length}")

    tokenizer = forward_head.tokenizer
    optimizer = torch.optim.AdamW(
        [p for p in forward_head.model.parameters() if p.requires_grad], lr=lr
    )

    n_batches = max(1, (n + batch_size - 1) // batch_size)
    print_interval = max(1, n_batches // 4)

    final_loss = float("nan")
    forward_head.model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss_sum = 0.0
        n_seen_batches = 0
        for b in range(n_batches):
            batch_idx = perm[b * batch_size: (b + 1) * batch_size]
            if batch_idx.numel() == 0:
                continue
            idx_list = batch_idx.tolist()
            batch_prompts = [prompts[i] for i in idx_list]
            batch_targets = [targets[i] for i in idx_list]

            encoded = tokenizer(
                batch_prompts, return_tensors="pt", padding=True, truncation=True,
                max_length=prompt_max_length,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            target_encoded = tokenizer(
                batch_targets, return_tensors="pt", padding=True, truncation=True,
                max_length=target_max_length,
            )
            labels = target_encoded["input_ids"].to(device)
            labels[labels == tokenizer.pad_token_id] = -100  # ignore pad positions in the loss

            optimizer.zero_grad()
            outputs = forward_head.model(
                input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"], labels=labels
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item()
            n_seen_batches += 1
            if (b + 1) % print_interval == 0 or (b + 1) == n_batches:
                log("train", f"[forward_head sft] epoch {epoch + 1}/{epochs} batch {b + 1}/{n_batches} "
                              f"loss={loss.item():.4f}")

        final_loss = epoch_loss_sum / max(1, n_seen_batches)
        log("train", f"[forward_head sft] epoch {epoch + 1}/{epochs} mean loss={final_loss:.4f}")

    forward_head.model.eval()
    status = f"sft_complete:mean_loss={final_loss:.4f}"
    return {"status": status, "final_loss": final_loss, "epochs_run": epochs}


def _forward_head_status(forward_head, train_split: dict, cfg: dict, device) -> str:
    """Real SFT (_sft_forward_head) when raw sequences are available via
    features['train']['sequences'] (added by a feature_extraction.py agent
    this wave); otherwise the same honest skip as before this session, since
    ForwardHead.build_prompts needs a raw amino-acid sequence string per
    protein (format_seq_to_go_prompt embeds the sequence as text in the
    prompt) and there is no fabricating that from fake sequences. Mirrors
    pipeline/auxiliary_heads.py's own honest-stub pattern for its missing
    per-residue-embedding input."""
    sequences = train_split.get("sequences")
    if not sequences:
        print(
            "[train] LIMITATION: ForwardHead instruction text2text fine-tuning needs raw "
            "amino-acid sequence strings (format_seq_to_go_prompt embeds the sequence as text), "
            "but features['train'] has no 'sequences' key (or it is empty/None) this run -- no raw "
            "sequences are threaded through yet. SKIPPING ForwardHead fine-tuning rather than "
            "fabricating training on fake prompt text. forward_head remains the base "
            "decoder_checkpoint, unfit."
        )
        return "skipped_needs_raw_sequences"

    go_ids_list = train_split["go_ids"]
    log("train", f"features['train']['sequences'] present (n={len(sequences)}) -- running real "
                  f"ForwardHead SFT instead of skipping")
    sft_result = _sft_forward_head(forward_head, sequences, go_ids_list, cfg, device)
    return sft_result["status"]


def run_training(model: dict, features: dict, cfg: dict, device, out_dir) -> dict:
    """Stage 6: rebuild MeanPoolBaseline with the real training-split GO-term
    vocabulary and train it (jointly with the LoRA-adapted encoder when
    encoder.peft_cfg is set and raw sequences are available, otherwise
    against static frozen-encoder embeddings as before), fit Triv3Baseline +
    ReverseRetriever on the real training split, and run real ForwardHead SFT
    when features['train']['sequences'] is present (honest skip otherwise).
    Returns + writes a summary dict to out_dir/train_result.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_split = features["train"]
    val_split = features.get("val", {}) or {}
    go_ids_list = train_split["go_ids"]
    protein_ids = train_split["protein_ids"]
    embeddings = train_split["embeddings"]  # (n, actual_dim) -- see hidden_dim note below

    # encoder/sequences/use_joint_lora gate, computed ONCE here and reused
    # below (both for picking MeanPoolBaseline's hidden_dim and for deciding
    # which training path step 4/4b take) -- single source of truth instead
    # of two separately-written copies of the same condition drifting apart.
    encoder = model.get("encoder")
    sequences = train_split.get("sequences")
    use_joint_lora = bool(encoder is not None and getattr(encoder, "peft_cfg", None) and sequences)

    if use_joint_lora:
        # Joint-LoRA fine-tuning (_train_joint_lora_mean_pool below) NEVER
        # consumes features["train"]["embeddings"] -- it re-tokenizes and
        # re-runs encoder.mean_pool(..., grad_enabled=True) itself, fresh,
        # one mini-batch at a time (see research_workspace/design_notes/
        # LORA_OOM_FIX.md). Those online embeddings are the encoder's RAW
        # hidden_dim (e.g. 480 for ESM2-35M) -- pipeline/feature_selection.py's
        # static PCA only ever touches the eagerly-extracted
        # features["train"]["embeddings"] tensor, which this path ignores.
        # Building MeanPoolBaseline at the PCA-reduced embeddings.shape[-1]
        # here would silently construct a nn.Linear with the wrong input
        # width and crash with a shape mismatch the first time a real batch
        # reaches it in step 4 below. Use the encoder's real raw hidden_dim
        # instead whenever the joint-LoRA path will actually run.
        hidden_dim = int(encoder.hidden_dim)
        log("train", f"use_joint_lora=True: building MeanPoolBaseline at encoder.hidden_dim={hidden_dim} "
                      f"(raw) -- NOT the PCA-reduced features['train']['embeddings'].shape[-1]="
                      f"{embeddings.shape[-1]}, which joint-LoRA training never consumes")
    else:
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

    log("train", f"run_training: {len(protein_ids)} training rows, hidden_dim={hidden_dim}, "
                  f"use_joint_lora={use_joint_lora}")

    # 1. Real GO-term vocabulary, alphabetical (deterministic) order.
    term_vocab = _build_term_vocab(go_ids_list)
    log("train", f"built real term_vocab from training split: size={len(term_vocab)} (sorted alphabetically)")

    # 1b. Real organism vocabulary from features['train']['organisms'] -- a
    #     100%-populated organism string column (e.g. "Homo sapiens (Human)"),
    #     parallel to features['train']['sequences'], confirmed available this
    #     session. Falls back to the old n_taxa=1 unknown-only placeholder
    #     (honest, not fabricated) if 'organisms' is missing/empty on some run.
    organisms = train_split.get("organisms")
    if organisms:
        organism_vocab, organism_to_idx = _build_organism_vocab(organisms)
        log("train", f"built real organism_vocab from training split: size={len(organism_vocab)} "
                      f"(index 0 = unknown bucket, {len(organism_vocab) - 1} distinct organisms, "
                      f"sorted alphabetically)")
    else:
        organism_vocab, organism_to_idx = ["<unknown>"], {}
        print(
            "[train] WARNING: features['train']['organisms'] is missing/empty this run -- "
            "TaxonEmbedding falls back to the n_taxa=1 unknown-only placeholder rather than "
            "fabricating organism ids."
        )

    # Per-row organism -> int id, same row order as embeddings/protein_ids/go_ids_list,
    # for the static-embeddings mean_pool_baseline training path below (step 4's else
    # branch). None when organisms were not available this run.
    train_taxon_ids = (
        torch.tensor([organism_to_idx.get(org, 0) for org in organisms], dtype=torch.long)
        if organisms else None
    )

    # 1c. Rebuild TaxonEmbedding with the real n_taxa (pipeline/model.py's build_model only
    #     had a placeholder n_taxa=1 -- same rebuild-with-real-sizes pattern as term_vocab/
    #     mean_pool_baseline below). Organism-based TaxonEmbedding is now wired into
    #     mean_pool_baseline's forward (concatenated into the pooled representation before
    #     the final classification layer) instead of being built and discarded.
    taxon_embed_dim = int(cfg.get("model", {}).get("taxon_embed_dim", 32))
    taxon_embedding = TaxonEmbedding(n_taxa=len(organism_vocab), embed_dim=taxon_embed_dim).to(device)
    model["taxon_embedding"] = taxon_embedding
    model["organism_vocab"] = organism_vocab
    log("train", f"rebuilt model['taxon_embedding'] with real n_taxa={len(organism_vocab)} "
                  f"(organism field now available from feature_extraction.py); stored "
                  f"model['organism_vocab'] for pipeline/evaluate.py")

    # 2. Rebuild MeanPoolBaseline with the real vocab size AND the real-sized
    #    TaxonEmbedding wired in, replace it in `model`, and store term_vocab on
    #    `model` so pipeline/evaluate.py can map logits -> term strings.
    mean_pool_baseline = MeanPoolBaseline(
        hidden_dim=hidden_dim, vocab_size=len(term_vocab), taxon_embedding=taxon_embedding
    ).to(device)
    model["mean_pool_baseline"] = mean_pool_baseline
    model["term_vocab"] = term_vocab
    log("train", f"rebuilt model['mean_pool_baseline'] with real vocab_size={len(term_vocab)} and "
                  f"taxon_embedding wired (n_taxa={len(organism_vocab)}); stored model['term_vocab'] "
                  f"for pipeline/evaluate.py")

    # 2b. Rebuild sparse_term_local_head with the real vocab too -- build_model
    #     only had a placeholder vocab_size (see pipeline/model.py build_model).
    #     IMPORTANT: unlike mean_pool_baseline, STLE consumes RAW per-residue
    #     encoder hidden states (encoder.encode_residues), never the
    #     PCA-reduced pooled `hidden_dim` (e.g. 67) computed above -- PCA
    #     (pipeline/feature_selection.py) only ever reduces pooled
    #     embeddings, never per-residue hidden states. Using the pooled
    #     `hidden_dim` here would build a Linear(67, key_dim) that then gets
    #     fed real (batch, seq_len, encoder.hidden_dim) tensors and crashes
    #     with a shape mismatch -- confirmed live this session. Use the
    #     encoder's own raw hidden_dim instead, falling back to the pooled
    #     one only if no encoder is available to ask.
    stle_hidden_dim = int(encoder_for_stle.hidden_dim) if (encoder_for_stle := model.get("encoder")) is not None else hidden_dim
    sparse_term_local_head = SparseTermLocalHead(hidden_dim=stle_hidden_dim, n_terms=len(term_vocab)).to(device)
    model["sparse_term_local_head"] = sparse_term_local_head
    log("train", f"rebuilt model['sparse_term_local_head'] with real vocab_size={len(term_vocab)}, "
                  f"hidden_dim={stle_hidden_dim} (encoder's raw per-residue width, NOT the "
                  f"PCA-reduced pooled hidden_dim={hidden_dim})")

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

    # class_weights.npz path per pipeline/data_balance.py (writes to
    # cfg["train"]["output_dir"]) -- shared by every _build_loss call below.
    class_weights_path = str(Path(cfg["train"]["output_dir"]) / "class_weights.npz")

    # 4. Train mean_pool_baseline; checkpoint its state dict. If LoRA is active
    #    on the encoder AND raw sequences are available this run, jointly
    #    fine-tune the LoRA-adapted encoder + mean_pool_baseline together
    #    instead of training the baseline alone against the static
    #    (frozen-pass) embeddings -- see _train_joint_lora_mean_pool's
    #    docstring on why that split-brain setup is avoided.
    # (encoder/sequences/use_joint_lora already computed once above, when
    # hidden_dim was picked -- reused here rather than recomputed.)
    joint_lora_result = None
    if use_joint_lora:
        log("train", f"encoder.peft_cfg is set and features['train']['sequences'] is present "
                      f"(n={len(sequences)}) -- running joint LoRA + mean_pool_baseline fine-tuning "
                      f"instead of static-embedding training")
        organisms_iter = organisms if organisms else [None] * len(sequences)
        train_rows = [
            {"sequence": seq, "go_ids": ids, "organism": org}
            for seq, ids, org in zip(sequences, go_ids_list, organisms_iter)
        ]
        joint_lora_result = _train_joint_lora_mean_pool(
            encoder, mean_pool_baseline, train_rows, cfg, device, class_weights_path=class_weights_path,
            organism_to_idx=organism_to_idx if organisms else None
        )
        final_loss = joint_lora_result["epoch_losses"][-1] if joint_lora_result["epoch_losses"] else float("nan")
    else:
        final_loss = _train_mean_pool_baseline(
            mean_pool_baseline, embeddings, train_labels, cfg, device, term_vocab,
            class_weights_path=class_weights_path, taxon_ids=train_taxon_ids
        )

    ckpt_path = out_dir / "mean_pool_baseline.pt"
    torch.save(mean_pool_baseline.state_dict(), ckpt_path)
    log("train", f"checkpointed mean_pool_baseline to {ckpt_path}")

    # 4b. SparseTermLocalHead ("STLE") training -- same LoRA+sequences gate as
    #     the joint-LoRA mean-pool path above, since STLE also needs
    #     per-residue gradients flowing through a LoRA-adapted encoder.
    stle_training = None
    if use_joint_lora:
        log("train", f"encoder.peft_cfg is set and features['train']['sequences'] is present "
                      f"(n={len(sequences)}) -- running SparseTermLocalHead training")
        stle_train_rows = [{"sequence": seq, "go_ids": ids} for seq, ids in zip(sequences, go_ids_list)]
        stle_training = _train_sparse_term_local_head(
            encoder, sparse_term_local_head, stle_train_rows, cfg, device,
            class_weights_path=class_weights_path
        )
    else:
        print(
            "[train] SparseTermLocalHead training SKIPPED: encoder.peft_cfg is not set, or "
            "features['train']['sequences'] is not available this run -- STLE needs per-residue "
            "gradients flowing through a LoRA-adapted encoder, same condition as joint-LoRA "
            "mean-pool training above. sparse_term_local_head remains randomly initialized."
        )

    if stle_training is not None:
        stle_ckpt_path = out_dir / "sparse_term_local_head.pt"
        torch.save(sparse_term_local_head.state_dict(), stle_ckpt_path)
        log("train", f"checkpointed sparse_term_local_head to {stle_ckpt_path}")
    else:
        log("train", "NOT checkpointing sparse_term_local_head -- it never trained this run "
                      "(would be a meaningless, randomly-initialized checkpoint)")

    # 5. Fit triv3_baseline on the real training-split term-frequency ranking.
    freq_ranking = _term_frequency_ranking(go_ids_list)
    model["triv3_baseline"].fit(freq_ranking)
    log("train", "fit triv3_baseline on real training-split term-frequency ranking")

    # 6. Fit reverse_retriever (reduced info: protein_id stands in for raw sequence, see above).
    reverse_retriever_fitted = _fit_reverse_retriever(model["reverse_retriever"], protein_ids, sequences, go_ids_list)

    # 7. forward_head: real SFT when features['train']['sequences'] is present, honest skip otherwise.
    forward_head_status = _forward_head_status(model["forward_head"], train_split, cfg, device)

    result = {
        "term_vocab_size": len(term_vocab),
        "mean_pool_baseline_final_loss": final_loss,
        "joint_lora_training": joint_lora_result,
        "stle_training": stle_training,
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
