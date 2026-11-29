"""GO hierarchy utilities: load the GO DAG and propagate labels along the
true-path rule (if a child term is annotated, all its ancestors are too).

Prefers a real OBO file (via goatools) when one is configured and reachable.
Falls back to a small synthetic placeholder hierarchy otherwise, so
downstream code always has something real to run against.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from pipeline.config import log

# A tiny synthetic GO-like hierarchy used when the real OBO file is not
# available. Shaped like a plausible fragment of GO: one root, a couple of
# mid-level terms, and leaves under them.
_SYNTHETIC_PARENTS = {
    "GO:0000001": [],                              # root (e.g. "biological_process"-like stand-in)
    "GO:0000002": ["GO:0000001"],
    "GO:0000003": ["GO:0000001"],
    "GO:0000004": ["GO:0000002"],
    "GO:0000005": ["GO:0000002"],
    "GO:0000006": ["GO:0000003"],
    "GO:0000007": ["GO:0000004", "GO:0000006"],     # multi-parent term
}


def _build_synthetic_go_graph() -> Dict[str, Any]:
    """Build the placeholder GO hierarchy and report its size."""
    print("[go_vocabulary] Building synthetic placeholder GO hierarchy (no real OBO available)")
    terms = set(_SYNTHETIC_PARENTS.keys())
    n_edges = sum(len(parents) for parents in _SYNTHETIC_PARENTS.values())
    print(f"[go_vocabulary] Synthetic hierarchy: {len(terms)} GO terms, {n_edges} parent edges")
    names = {term_id: f"synthetic term {term_id}" for term_id in _SYNTHETIC_PARENTS}
    return {
        "terms": terms,
        "parents": {term: list(parents) for term, parents in _SYNTHETIC_PARENTS.items()},
        "names": names,
        "defs": {term_id: "" for term_id in _SYNTHETIC_PARENTS},
        "synthetic": True,
    }


def _build_graph_from_godag(godag: Any) -> Dict[str, Any]:
    """Flatten a goatools GODag object into our plain dict representation."""
    terms = set(godag.keys())
    parents: Dict[str, List[str]] = {}
    names: Dict[str, str] = {}
    defs: Dict[str, str] = {}
    for term_id, term in godag.items():
        parents[term_id] = [p.id for p in getattr(term, "parents", [])]
        names[term_id] = getattr(term, "name", "") or ""
        defs[term_id] = getattr(term, "defn", "") or ""
    n_edges = sum(len(p) for p in parents.values())
    print(f"[go_vocabulary] Loaded real GO DAG: {len(terms)} GO terms, {n_edges} parent edges")
    return {"terms": terms, "parents": parents, "names": names, "defs": defs, "synthetic": False}


def load_go_graph(cfg: dict) -> dict:
    """Load the GO hierarchy: a real OBO file if configured and reachable,
    otherwise a synthetic placeholder hierarchy marked with synthetic=True."""
    obo_path = cfg.get("go", {}).get("obo_path")
    if obo_path and Path(obo_path).exists():
        try:
            from goatools.obo_parser import GODag

            log("go_vocabulary", f"Loading GO OBO file: {obo_path}")
            godag = GODag(str(obo_path))
            return _build_graph_from_godag(godag)
        except ImportError:
            print("[go_vocabulary] goatools not installed -- cannot parse OBO file, falling back to synthetic hierarchy")
        except Exception as exc:  # malformed file, parse error, etc.
            print(f"[go_vocabulary] Failed to load GO OBO file ({exc}), falling back to synthetic hierarchy")
    else:
        print(f"[go_vocabulary] No reachable GO OBO file configured (obo_path={obo_path!r}), using synthetic hierarchy")
    return _build_synthetic_go_graph()


def propagate_labels(term_ids: list, go_graph: dict) -> list:
    """Expand a list of directly-annotated GO term IDs to include all
    ancestors (true-path rule), deduplicated. Prints how many terms were
    added by propagation."""
    parents = go_graph.get("parents", {})
    propagated = set(term_ids)
    frontier = list(term_ids)
    while frontier:
        next_frontier = []
        for term_id in frontier:
            for parent_id in parents.get(term_id, []):
                if parent_id not in propagated:
                    propagated.add(parent_id)
                    next_frontier.append(parent_id)
        frontier = next_frontier
    n_added = len(propagated) - len(set(term_ids))
    print(f"[go_vocabulary] Propagated labels: {len(set(term_ids))} direct terms -> {len(propagated)} total ({n_added} ancestors added)")
    return sorted(propagated)


def is_valid_term(term_id: str, go_graph: dict) -> bool:
    """Check whether term_id is a member of the loaded GO graph."""
    return term_id in go_graph.get("terms", set())
