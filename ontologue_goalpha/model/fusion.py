"""Identity-weighted score fusion for mid-homology proteins.

Implements the continuous weighting of Liu et al. 2024 (InterLabelGO+),
exposed here under a name that matches the model flow:

    high sequence identity  -> trust homology more
    low / mid identity      -> trust the sequence model more

w(ID) = alpha + (1 - alpha) * exp(-k * ID)
score = w * neural + (1 - w) * homology
"""

from __future__ import annotations

import numpy as np

from ontologue_goalpha.model.base import ScoreMatrix


class IdentityWeightedFusion:
    """Score-level fuse of homology and sequence evidence by identity."""

    def __init__(
        self,
        *,
        alpha: float = 0.33,
        k: float = 3.0,
        hi_id_thr: float = 0.95,
        hi_id_floor: float | None = None,
    ):
        self.alpha = float(alpha)
        self.k = float(k)
        self.hi_id_thr = float(hi_id_thr)
        self.hi_id_floor = hi_id_floor

    def weights(self, identity: np.ndarray) -> np.ndarray:
        id_bar = np.asarray(identity, dtype=np.float64).reshape(-1)
        if id_bar.size and id_bar.max() > 1.0 + 1e-6:
            id_bar = id_bar / 100.0
        id_bar = np.clip(id_bar, 0.0, 1.0)
        w = self.alpha + (1.0 - self.alpha) * np.exp(-self.k * id_bar)
        if self.hi_id_floor is not None:
            mask = id_bar >= self.hi_id_thr
            if np.any(mask):
                w = np.where(mask, np.minimum(w, float(self.hi_id_floor)), w)
        return w.astype(np.float64)

    def fuse(
        self,
        homology: ScoreMatrix,
        sequence: ScoreMatrix,
        identity: np.ndarray,
    ) -> ScoreMatrix:
        if homology.shape != sequence.shape:
            raise ValueError(
                f"fusion shape mismatch homology={homology.shape} "
                f"sequence={sequence.shape}"
            )
        w = self.weights(identity)
        if len(w) != homology.shape[0]:
            raise ValueError("identity length does not match proteins")
        out = w[:, None] * sequence.values + (1.0 - w)[:, None] * homology.values
        print(
            f"[IdentityWeightedFusion] alpha={self.alpha} k={self.k} "
            f"floor={self.hi_id_floor} w_mean={float(w.mean()):.3f}",
            flush=True,
        )
        return ScoreMatrix(
            out.astype(np.float32),
            homology.protein_ids,
            homology.term_ids,
            name="identity_weighted",
        )
