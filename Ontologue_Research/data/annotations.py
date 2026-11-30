"""Train-only annotation utilities."""
from __future__ import annotations

from collections import Counter


ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}


def term_counts(rows) -> Counter:
    c = Counter()
    for r in rows:
        for t in r.get("labels") or []:
            if t not in ROOTS:
                c[t] += 1
    return c


def label_sets(rows) -> list[set[str]]:
    return [{t for t in (r.get("labels") or []) if t not in ROOTS} for r in rows]
