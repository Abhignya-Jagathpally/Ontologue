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

import numpy as np
import torch
from sklearn.decomposition import PCA

from pipeline.config import log

# Non-learned selection rule: smallest k whose cumulative explained-variance
# ratio reaches this threshold, unless cfg overrides n_components directly.
EXPLAINED_VARIANCE_TARGET = 0.95
N_SPECTRUM_PRINTED = 20


def select_features(features: dict, cfg: dict) -> dict:
    """Fit PCA on features["train"]["embeddings"], apply to train/val/test.

    Returns the same dict shape with "embeddings" replaced by the reduced
    tensor, plus "selection_method"="pca_static", "n_components", and
    "explained_variance_ratio" on each split's dict.
    """
    train_embeddings = features["train"]["embeddings"]  # (n_train, hidden_dim)
    n_train, hidden_dim = train_embeddings.shape
    log(
        "feature_selection",
        f"fitting static PCA on train embeddings: n_train={n_train} hidden_dim={hidden_dim}",
    )

    train_np = train_embeddings.numpy()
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
        reduced_np = pca.transform(split["embeddings"].numpy())  # (n_rows, n_components)
        reduced = torch.from_numpy(reduced_np).float()

        print(
            f"[feature_selection] {split_name}: dims {before_dim} -> {n_components} "
            f"(shape {tuple(reduced.shape)})"
        )

        result[split_name] = {
            "embeddings": reduced,
            "go_ids": split["go_ids"],
            "protein_ids": split["protein_ids"],
            "selection_method": "pca_static",
            "n_components": n_components,
            "explained_variance_ratio": explained_variance_ratio,
        }

    return result
