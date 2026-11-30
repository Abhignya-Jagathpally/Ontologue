"""Development selection between refined scores and the competitive anchor."""
from __future__ import annotations


def accept(delta: float, min_delta: float) -> bool:
    return delta >= min_delta
