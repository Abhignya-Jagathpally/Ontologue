"""Static (non-learned) dimensionality reduction of mean-pool embeddings.

Flat function module (no classes) -- see pipeline/config.py and main.py for
the style this project follows. Per research_workspace/literature/
05_architecture_novelty.md section 1 and research_workspace/GUARDRAILS.md,
feature selection in this project must be STATIC: a from-scratch learned
selector/router/gate/autoencoder over embeddings is 0-for-4 in this
project's history (dense local-evidence router, learned slot pooling,
sparse autoencoder, learned stacker/re-ranker all lost or were
inconclusive). This module fits PCA on train embeddings ONLY, picks a
component count via a fixed non-learned rule (cumulative explained-variance
threshold, or a config override), and applies the same fitted projection to
val/test. No gradient, no training loop, no learned gate anywhere here.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA

from pipeline.config import log

# Non-learned selection rule: smallest k whose cumulative explained-variance
# ratio reaches this threshold, unless cfg overrides n_components directly.
EXPLAINED_VARIANCE_TARGET = 0.95
N_SPECTRUM_PRINTED = 20


def select_features(features: dict, cfg: dict) -> dict:
    """Fit PCA on features["train"]["embeddings"], apply to train/val/test --
    UNLESS joint-LoRA is active, in which case PCA is bypassed entirely (see
    the use_joint_lora check below) and embeddings pass through unchanged on
    all splits.

    Returns the same dict shape with "embeddings" replaced by the reduced
    (or, under joint-LoRA, untouched) tensor, plus "selection_method",
    "n_components", and "explained_variance_ratio" on each split's dict.
    """
    train_embeddings = features["train"]["embeddings"]  # (n_train, hidden_dim)
    n_train, hidden_dim = train_embeddings.shape

    # Joint-LoRA bypass: same condition pipeline/train.py's run_training uses
    # to decide use_joint_lora (`encoder is not None and
    # getattr(encoder, "peft_cfg", None) and sequences`), reconstructed here
    # from cfg since this function never gets the encoder object itself.
    # pipeline/esm_encoder.py's ESMEncoder.__init__ sets
    # `self.peft_cfg = encoder_cfg.get("peft")` directly from
    # cfg["encoder"]["peft"] (not "peft_cfg" -- that's only the in-memory
    # attribute name on the encoder instance), and main.py always builds the
    # encoder before calling select_features in Stage 4, so checking
    # cfg["encoder"].get("peft") here is an exact proxy for encoder.peft_cfg.
    #
    # Why bypass instead of matching dimensions some other way: when
    # joint-LoRA is active, pipeline/train.py's joint-LoRA training loop
    # (_train_joint_lora_mean_pool) never consumes this module's output at
    # all -- it re-tokenizes and re-runs encoder.mean_pool(...,
    # grad_enabled=True) fresh per mini-batch, and builds MeanPoolBaseline at
    # encoder.hidden_dim (raw width, e.g. 480), not at whatever width this
    # module would produce. A static PCA fit here would therefore not even
    # match what training builds for consistency's sake -- it would be
    # actively wrong twice over:
    #   1. Dimension mismatch: anything downstream that DOES read this
    #      module's output for val/test (e.g. pipeline/evaluate.py's
    #      mean-pool scorer) would receive PCA-reduced (~127-wide) vectors
    #      against a model built for the encoder's raw width (e.g. 480 +
    #      taxon-embedding width) -- this is the exact Stage 8 crash this fix
    #      addresses (`RuntimeError: addmm: mat1 and mat2 shapes cannot be
    #      multiplied (498x127 and 512x3543)`).
    #   2. Conceptual mismatch, independent of (1): PCA fit on a frozen
    #      pretrained embedding space doesn't make sense when the encoder
    #      itself is being fine-tuned -- the embedding space shifts every
    #      epoch as the LoRA adapters train, so a PCA basis fit once, before
    #      training even starts, on train-split embeddings from the
    #      not-yet-trained encoder is stale by the first gradient step and
    #      only gets staler. "PCA-then-train" is only a coherent pipeline
    #      when the encoder is frozen and its embeddings are static for the
    #      whole run -- true for `full`/`smoke`, never true for
    #      `full_lora`/`lora_debug`. Skipping PCA for joint-LoRA isn't just a
    #      dimension-matching hack to avoid the crash above; it's the
    #      conceptually correct choice for this training mode.
    train_sequences = features["train"].get("sequences")
    use_joint_lora = bool(cfg.get("encoder", {}).get("peft")) and bool(train_sequences)

    if use_joint_lora:
        log(
            "feature_selection",
            f"joint-LoRA active (cfg['encoder']['peft'] is set and train sequences are "
            f"available) -- BYPASSING PCA entirely, passing raw embeddings through "
            f"unchanged (hidden_dim={hidden_dim}) on train/val/test alike. PCA fit on a "
            f"frozen embedding space doesn't apply once the encoder itself is being "
            f"fine-tuned (the embedding space shifts every epoch), and "
            f"pipeline/train.py's joint-LoRA path builds MeanPoolBaseline at the "
            f"encoder's raw hidden_dim anyway -- a PCA-reduced width here would mismatch "
            f"it and crash downstream (Stage 8 evaluate) the way static PCA previously did.",
        )
        result: dict = {"hidden_dim": hidden_dim, "pre_selection_hidden_dim": features["hidden_dim"]}
        for split_name in ("train", "val", "test"):
            split = features[split_name]
            print(
                f"[feature_selection] {split_name}: PCA bypassed (joint-LoRA active) -- "
                f"dims unchanged at {hidden_dim} (shape {tuple(split['embeddings'].shape)})"
            )
            result[split_name] = {
                "embeddings": split["embeddings"],
                "go_ids": split["go_ids"],
                "protein_ids": split["protein_ids"],
                "sequences": split["sequences"],
                "organisms": split["organisms"],
                "selection_method": "none_joint_lora_bypass",
                "n_components": hidden_dim,
                "explained_variance_ratio": None,
            }
        return result

    log(
        "feature_selection",
        f"fitting static PCA on train embeddings: n_train={n_train} hidden_dim={hidden_dim}",
    )

    train_np = train_embeddings.detach().cpu().numpy()
    max_components = min(n_train, hidden_dim)
    pca_full = PCA(n_components=max_components)
    pca_full.fit(train_np)

    spectrum = pca_full.explained_variance_ratio_
    cumulative = np.cumsum(spectrum)
    n_print = min(N_SPECTRUM_PRINTED, len(spectrum))
    print(f"[feature_selection] eigenvalue spectrum (explained variance ratio), first {n_print} components:")
    for i in range(n_print):
        print(f"[feature_selection]   PC{i + 1}: evr={spectrum[i]:.6f} cumulative={cumulative[i]:.6f}")

    override_n = cfg.get("encoder", {}).get("feature_selection", {}).get("n_components")
    if override_n:
        n_components = int(min(override_n, max_components))
        print(
            f"[feature_selection] using config override n_components={n_components} "
            f"(cfg['encoder']['feature_selection']['n_components']={override_n})"
        )
    else:
        reached = np.searchsorted(cumulative, EXPLAINED_VARIANCE_TARGET) + 1
        n_components = int(min(reached, max_components))
        print(
            f"[feature_selection] no override set -- selecting smallest k reaching "
            f"{EXPLAINED_VARIANCE_TARGET:.0%} cumulative explained variance: "
            f"n_components={n_components} (cumulative evr={cumulative[n_components - 1]:.6f})"
        )

    pca = PCA(n_components=n_components)
    pca.fit(train_np)
    explained_variance_ratio = pca.explained_variance_ratio_.tolist()

    pca_path = Path(cfg["train"]["output_dir"]) / "pca.joblib"
    pca_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pca, pca_path)
    print(f"[feature_selection] wrote fitted PCA to {pca_path}")

    # NOTE: "hidden_dim" here intentionally becomes the POST-selection width
    # (n_components), not the encoder's raw hidden_dim -- this is the actual
    # embedding width every downstream consumer (model.py, train.py,
    # evaluate.py, clustering.py) will see on these tensors. A stale
    # pre-selection value here caused a real shape-mismatch bug in
    # pipeline/train.py's MeanPoolBaseline construction (480 vs 67) that had
    # to be worked around locally -- fixed at the source here instead.
    result: dict = {"hidden_dim": n_components, "pre_selection_hidden_dim": features["hidden_dim"]}
    for split_name in ("train", "val", "test"):
        split = features[split_name]
        before_dim = split["embeddings"].shape[-1]
        reduced_np = pca.transform(split["embeddings"].detach().cpu().numpy())  # (n_rows, n_components)
        reduced = torch.from_numpy(reduced_np).float()

        print(
            f"[feature_selection] {split_name}: dims {before_dim} -> {n_components} "
            f"(shape {tuple(reduced.shape)})"
        )

        result[split_name] = {
            "embeddings": reduced,
            "go_ids": split["go_ids"],
            "protein_ids": split["protein_ids"],
            "sequences": split["sequences"],  # pure passthrough -- PCA never touches sequences
            "organisms": split["organisms"],  # pure passthrough -- PCA never touches organisms
            "selection_method": "pca_static",
            "n_components": n_components,
            "explained_variance_ratio": explained_variance_ratio,
        }

    return result
