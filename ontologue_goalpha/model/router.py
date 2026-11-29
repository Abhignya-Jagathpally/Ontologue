"""Homology-gated evidence router — core of the Ontologue GOAlpha model.

Flow
----
1. dense identity  -> homology scores (HiGO-style knn floor)
2. mid identity    -> IdentityWeightedFusion(homology, sequence)
3. blind / no-hit  -> sequence model, optionally mixed with retrieval evidence

Retrieval is anything that implements EvidenceArm (domain map, FAISS neighbor
transfer, GO-text retrieve). Dense bins never leave the homology floor.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ontologue_goalpha.model.base import IdentityBinning, ScoreMatrix
from ontologue_goalpha.model.fusion import IdentityWeightedFusion


class EvidenceRouter:
    """Route GO evidence by sequence-identity stratum.

    This is the proposed model object. External name: Ontologue-GOAlpha.
    """

    BLIND_IA_DELTA_PREREG = 0.05
    GE80_REGRESSION_EPS = 0.005

    def __init__(
        self,
        *,
        alpha: float = 0.25,
        k: float = 4.0,
        hi_id_floor: float | None = 0.15,
        blind_retrieval_mix: float = 0.50,
    ):
        self.fusion = IdentityWeightedFusion(
            alpha=alpha, k=k, hi_id_floor=hi_id_floor,
        )
        self.blind_retrieval_mix = float(blind_retrieval_mix)
        print(
            f"[EvidenceRouter] alpha={alpha} k={k} "
            f"hi_floor={hi_id_floor} blind_mix={self.blind_retrieval_mix}",
            flush=True,
        )

    def forward(
        self,
        homology: ScoreMatrix,
        sequence: ScoreMatrix,
        identity_bins: Sequence[str],
        *,
        identity: Optional[np.ndarray] = None,
        retrieval: Optional[ScoreMatrix] = None,
    ) -> ScoreMatrix:
        if homology.shape != sequence.shape:
            raise ValueError(
                f"homology {homology.shape} vs sequence {sequence.shape}"
            )
        bins = IdentityBinning(identity_bins)
        if len(bins.bins) != homology.shape[0]:
            raise ValueError("identity_bins length mismatch")
        print(f"[EvidenceRouter] {bins.summary()}", flush=True)

        if identity is not None:
            mid = self.fusion.fuse(homology, sequence, identity)
            out = np.array(mid.values, copy=True)
        else:
            out = np.array(sequence.values, copy=True)
            if bins.mid.any():
                out[bins.mid] = (
                    0.5 * homology.values[bins.mid]
                    + 0.5 * sequence.values[bins.mid]
                )

        if bins.dense.any():
            out[bins.dense] = homology.values[bins.dense]

        if bins.blind.any():
            base = sequence.values[bins.blind]
            if retrieval is not None:
                if retrieval.shape != homology.shape:
                    raise ValueError("retrieval shape mismatch")
                lam = float(np.clip(self.blind_retrieval_mix, 0.0, 1.0))
                out[bins.blind] = (
                    (1.0 - lam) * base + lam * retrieval.values[bins.blind]
                )
            else:
                out[bins.blind] = base

        return ScoreMatrix(
            np.clip(out, 0.0, 1.0).astype(np.float32),
            homology.protein_ids,
            homology.term_ids,
            name="ontologue_routed",
        )

    @staticmethod
    def kill_report(
        *,
        ia_dense_homology: float,
        ia_dense_routed: float,
        ia_blind_homology: float,
        ia_blind_routed: float,
    ) -> dict:
        ge80_drop = float(ia_dense_homology - ia_dense_routed)
        blind_delta = float(ia_blind_routed - ia_blind_homology)
        return {
            "ge80_drop": ge80_drop,
            "ge80_ok": ge80_drop <= EvidenceRouter.GE80_REGRESSION_EPS,
            "blind_delta": blind_delta,
            "blind_ok": blind_delta >= EvidenceRouter.BLIND_IA_DELTA_PREREG,
            "pass_both": (
                ge80_drop <= EvidenceRouter.GE80_REGRESSION_EPS
                and blind_delta >= EvidenceRouter.BLIND_IA_DELTA_PREREG
            ),
        }


# Back-compat alias used by earlier scripts
HomologyGatedGOAlpha = EvidenceRouter
