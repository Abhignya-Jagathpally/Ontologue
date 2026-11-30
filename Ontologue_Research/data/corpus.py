"""Corpus handle for the refinement stage (reuses contemporary prepared data)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .partition import Partitions, load_partitions, verify_zero_cross_hits


@dataclass
class Corpus:
    partitions: Partitions
    ontology_path: str
    ia_path: str


def prepare_from_contemporary(prepared: Path, ontology: str, ia: str) -> Corpus:
    parts = verify_zero_cross_hits(load_partitions(prepared))
    return Corpus(partitions=parts, ontology_path=ontology, ia_path=ia)
