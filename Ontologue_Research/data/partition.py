"""Partition loading and homology-screen verification."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ontologue.data import jsonlines


@dataclass
class Partitions:
    train: list
    validation: list
    audit: list
    quality: dict
    manifest: dict
    path: Path


def load_partitions(prepared: Path) -> Partitions:
    prepared = Path(prepared)
    quality = json.loads((prepared / "quality.json").read_text())
    manifest = json.loads((prepared / "manifest.json").read_text())
    return Partitions(
        train=list(jsonlines(prepared / "train.jsonl")),
        validation=list(jsonlines(prepared / "validation.jsonl")),
        audit=list(jsonlines(prepared / "audit.jsonl")),
        quality=quality,
        manifest=manifest,
        path=prepared,
    )


def verify_zero_cross_hits(partitions: Partitions) -> Partitions:
    rounds = partitions.quality.get("rounds") or []
    if not rounds:
        raise ValueError("Missing split verification rounds")
    hits = rounds[-1].get("hits") or {}
    bad = {k: v for k, v in hits.items() if v}
    if bad:
        raise ValueError(f"Cross-partition hits remain: {bad}")
    return partitions
