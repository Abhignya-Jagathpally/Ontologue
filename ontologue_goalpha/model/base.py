"""Abstract evidence arm and score container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class ScoreMatrix:
    """N proteins x T terms, probabilities in [0, 1]."""

    values: np.ndarray
    protein_ids: Sequence[str]
    term_ids: Sequence[str]
    name: str = "scores"

    def __post_init__(self) -> None:
        v = np.asarray(self.values, dtype=np.float32)
        if v.ndim != 2:
            raise ValueError(f"{self.name}: expected 2D, got {v.shape}")
        if v.shape[0] != len(self.protein_ids):
            raise ValueError(
                f"{self.name}: n_proteins {v.shape[0]} != ids {len(self.protein_ids)}"
            )
        if v.shape[1] != len(self.term_ids):
            raise ValueError(
                f"{self.name}: n_terms {v.shape[1]} != vocab {len(self.term_ids)}"
            )
        object.__setattr__(self, "values", v)

    @property
    def shape(self):
        return self.values.shape

    def clip(self) -> "ScoreMatrix":
        return ScoreMatrix(
            np.clip(self.values, 0.0, 1.0),
            self.protein_ids,
            self.term_ids,
            name=self.name,
        )


class EvidenceArm(ABC):
    """One named source of GO evidence (homology, neural, domain, retrieval)."""

    name: str = "arm"

    @abstractmethod
    def predict(self, protein_ids: Sequence[str], term_ids: Sequence[str]) -> ScoreMatrix:
        """Return P(term | protein) for the requested ids."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class IdentityBinning:
    """HiGO 7-bin + legacy 5-bin labels -> dense / mid / blind masks."""

    BLIND = frozenset({"no_hit", "<30", "lt30"})
    DENSE = frozenset({"100", "95-99.9", "80-95", "ge80"})
    MID = frozenset({"50-80", "50_80", "30-50", "30_50"})

    def __init__(self, bins: Sequence[str]):
        self.bins = np.asarray(bins)
        if self.bins.ndim != 1:
            raise ValueError("bins must be 1D")

    @property
    def blind(self) -> np.ndarray:
        return np.isin(self.bins, list(self.BLIND))

    @property
    def dense(self) -> np.ndarray:
        return np.isin(self.bins, list(self.DENSE))

    @property
    def mid(self) -> np.ndarray:
        return np.isin(self.bins, list(self.MID))

    def summary(self) -> str:
        n = len(self.bins)
        return (
            f"n={n} dense={int(self.dense.sum())} "
            f"mid={int(self.mid.sum())} blind={int(self.blind.sum())}"
        )
