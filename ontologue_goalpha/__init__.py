"""Ontologue-GOAlpha — homology-gated multi-evidence GO predictor.

Dense identity keeps a HiGO-style homology floor. Mid identity uses
identity-weighted fusion of homology and sequence scores. Blind / no-hit
proteins draw on the sequence model plus retrieval evidence
(domain maps, FAISS neighbor transfer, GO text).

Benchmarks and published bars live in ``comparisons/``, not in this package.
"""

from ontologue_goalpha.model.fusion import IdentityWeightedFusion
from ontologue_goalpha.model.ltr import ScalarLTR
from ontologue_goalpha.model.router import EvidenceRouter, HomologyGatedGOAlpha

__all__ = [
    "EvidenceRouter",
    "HomologyGatedGOAlpha",
    "IdentityWeightedFusion",
    "ScalarLTR",
]
__version__ = "0.2.0"
