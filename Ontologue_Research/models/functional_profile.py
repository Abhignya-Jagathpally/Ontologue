"""Train-only functional term profiles for refinement evidence."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.annotations import term_counts


@dataclass
class FunctionalProfiles:
    terms: list[str]
    index: dict[str, int]
    features: np.ndarray  # [terms, F]
    reliability_prior: np.ndarray  # [terms]


def build_profiles(train_rows, topo, min_count: int, feature_dim: int) -> FunctionalProfiles:
    counts = term_counts(train_rows)
    n = len(topo["terms"])
    F = feature_dim
    X = np.zeros((n, F), dtype=np.float32)
    rel = np.zeros(n, dtype=np.float32)
    log_n = np.log1p(len(train_rows))
    for i, term in enumerate(topo["terms"]):
        c = counts.get(term, 0)
        depth = float(topo["depths"][i])
        ia = float(topo["ia"][i])
        # Standardized train-only evidence channels; zeros mean unavailable.
        X[i, 0] = c / max(len(train_rows), 1)
        X[i, 1] = np.log1p(c) / log_n
        X[i, 2] = depth / 18.0
        X[i, 3] = np.tanh(ia)
        X[i, 4] = 1.0 if c >= min_count else 0.0
        X[i, 5] = float(topo["ns"][i]) / 2.0
        # channels 6-7 reserved / unused => explicit zeros
        rel[i] = float(c >= min_count)
    # z-score non-zero columns for stability
    for j in range(F):
        col = X[:, j]
        if col.std() > 1e-8:
            X[:, j] = (col - col.mean()) / (col.std() + 1e-8)
    return FunctionalProfiles(terms=list(topo["terms"]), index=dict(topo["index"]), features=X, reliability_prior=rel)
