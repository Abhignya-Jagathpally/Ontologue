"""Model objects for Ontologue-GOAlpha."""

from ontologue_goalpha.model.arms import (
    DomainEvidenceArm,
    InterPro2GOArm,
    MatrixArm,
    NeighborTransferArm,
    RetrievalTransferArm,
    fuse_max,
    fuse_mix,
)
from ontologue_goalpha.model.base import EvidenceArm, IdentityBinning, ScoreMatrix
from ontologue_goalpha.model.fusion import IdentityWeightedFusion
from ontologue_goalpha.model.ltr import ScalarLTR
from ontologue_goalpha.model.router import EvidenceRouter, HomologyGatedGOAlpha

__all__ = [
    "EvidenceArm",
    "EvidenceRouter",
    "HomologyGatedGOAlpha",
    "IdentityBinning",
    "IdentityWeightedFusion",
    "ScoreMatrix",
    "MatrixArm",
    "DomainEvidenceArm",
    "InterPro2GOArm",
    "NeighborTransferArm",
    "RetrievalTransferArm",
    "ScalarLTR",
    "fuse_max",
    "fuse_mix",
]
