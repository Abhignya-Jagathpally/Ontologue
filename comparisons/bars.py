"""Published / internal bars with protocol tags (do not mix protocols blindly)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Bar:
    name: str
    metric: str
    value: float
    protocol: str
    note: str = ""


PUBLISHED_BARS: Dict[str, Bar] = {
    "higo_r2": Bar(
        "HiGO-R2",
        "IA-Fw_mean",
        0.7178,
        "external_claim",
        "Primary SOTA claim bar under matched cafaeval when possible",
    ),
    "higo_r2_knn_pfa": Bar(
        "HiGO-R2 knn alone (PFA TV2)",
        "IA-Fw_mean",
        0.7206,
        "pfa_tv2_parity_only",
        "Not identical protocol — measurement integrity only",
    ),
    "internal_knn": Bar(
        "Ontologue-v2 knn_sharp",
        "IA-Fw_mean",
        0.6974,
        "locked_bioreason_test_cafaeval",
        "Same scorer / split as primary",
    ),
    "gogpt_beam": Bar(
        "GO-GPT beam",
        "IA-Fw_mean",
        0.6866,
        "published_bar_tracked",
        "Secondary bar; beat under our scorer is necessary but not sufficient",
    ),
}
