"""Back-compat wrappers around IdentityWeightedFusion.

Prefer ``ontologue_goalpha.model.fusion.IdentityWeightedFusion`` in new code.
"""

from __future__ import annotations

import numpy as np

from ontologue_goalpha.model.base import ScoreMatrix
from ontologue_goalpha.model.fusion import IdentityWeightedFusion

DEFAULT_ALPHA = 0.33
DEFAULT_K = 3.0


def interlabelgo_weights(id_bar, **kwargs):
    fus = IdentityWeightedFusion(
        alpha=kwargs.get("alpha", DEFAULT_ALPHA),
        k=kwargs.get("k", DEFAULT_K),
        hi_id_thr=kwargs.get("hi_id_thr", 0.95),
        hi_id_floor=kwargs.get("hi_id_floor"),
    )
    return fus.weights(id_bar)


def interlabelgo_fuse(
    homology: ScoreMatrix,
    neural: ScoreMatrix,
    id_bar: np.ndarray,
    *,
    alpha: float = DEFAULT_ALPHA,
    k: float = DEFAULT_K,
    hi_id_thr: float = 0.95,
    hi_id_floor: float | None = None,
) -> ScoreMatrix:
    return IdentityWeightedFusion(
        alpha=alpha, k=k, hi_id_thr=hi_id_thr, hi_id_floor=hi_id_floor,
    ).fuse(homology, neural, id_bar)
