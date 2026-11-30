"""Load GO term names from an OBO file without importing the live site package."""
from __future__ import annotations

from pathlib import Path


def go_names(obo: str | Path) -> dict[str, str]:
    names: dict[str, str] = {}
    cur: str | None = None
    with Path(obo).open() as handle:
        for line in handle:
            if line.startswith("id: "):
                cur = line[4:].strip()
            elif line.startswith("name: ") and cur:
                names[cur] = line[6:].strip()
                cur = None
    return names
