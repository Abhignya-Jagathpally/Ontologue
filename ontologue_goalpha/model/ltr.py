"""GOLabeler-style scalar learning-to-rank over evidence arms."""

from __future__ import annotations

from itertools import product
from typing import Callable, Iterable, Sequence, Tuple

import numpy as np

from ontologue_goalpha.model.base import IdentityBinning, ScoreMatrix


class ScalarLTR:
    """Non-negative weights summing to 1, fit on validation IA.

    Dense bins optionally forced to pure knn (no ge80 regression).
    """

    def __init__(self, *, step: float = 0.25, gate_dense: bool = True):
        self.step = float(step)
        self.gate_dense = bool(gate_dense)
        self.weights: Tuple[float, float, float] | None = None

    def _grid(self) -> Iterable[Tuple[float, float, float]]:
        vals = np.round(np.arange(0.0, 1.0 + 1e-9, self.step), 6)
        for a, b, c in product(vals, repeat=3):
            if abs(a + b + c - 1.0) < 1e-6:
                yield (float(a), float(b), float(c))

    def mix(
        self,
        knn: ScoreMatrix,
        neural: ScoreMatrix,
        domain: ScoreMatrix,
        weights: Tuple[float, float, float],
        identity_bins: Sequence[str],
    ) -> ScoreMatrix:
        w = weights
        out = (w[0] * knn.values + w[1] * neural.values + w[2] * domain.values)
        out = out.astype(np.float32)
        if self.gate_dense:
            bins = IdentityBinning(identity_bins)
            if bins.dense.any():
                out[bins.dense] = knn.values[bins.dense]
        return ScoreMatrix(out, knn.protein_ids, knn.term_ids, name="scalar_ltr")

    def fit(
        self,
        knn: ScoreMatrix,
        neural: ScoreMatrix,
        domain: ScoreMatrix,
        identity_bins: Sequence[str],
        score_fn: Callable[[np.ndarray], float],
    ) -> Tuple[float, float, float]:
        """Maximize score_fn(P) over the weight grid. score_fn takes the matrix."""
        best_w = (1.0, 0.0, 0.0)
        best = -1.0
        n = 0
        for w in self._grid():
            n += 1
            P = self.mix(knn, neural, domain, w, identity_bins)
            s = float(score_fn(P.values))
            if s > best:
                best, best_w = s, w
        self.weights = best_w
        print(
            f"[ScalarLTR] grid_n={n} best_w={best_w} score={best:.4f} "
            f"gate_dense={self.gate_dense}",
            flush=True,
        )
        return best_w

    def predict(
        self,
        knn: ScoreMatrix,
        neural: ScoreMatrix,
        domain: ScoreMatrix,
        identity_bins: Sequence[str],
    ) -> ScoreMatrix:
        if self.weights is None:
            raise RuntimeError("ScalarLTR.fit() before predict()")
        return self.mix(knn, neural, domain, self.weights, identity_bins)
