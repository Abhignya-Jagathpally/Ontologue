"""GO ontology for the v2 pipeline: OBO parsing, namespaces, true-path
propagation over is_a + part_of (the relation set cafaeval propagates over),
and Information Accretion.

IA follows Clark & Radivojac (2013): IA(t) = -log2 P(t | Pa(t)), estimated
from training annotations as n(t) / n(all parents of t annotated). This is the
weighting cafaeval's `-ia` flag and CAFA's weighted Fmax / Smin expect.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set

import numpy as np

from pipeline.config import log

NAMESPACES = {"biological_process": "BPO", "molecular_function": "MFO", "cellular_component": "CCO"}
ROOTS = {"BPO": "GO:0008150", "MFO": "GO:0003674", "CCO": "GO:0005575"}


class GeneOntology:
    """Parsed go-basic.obo: parents over is_a + part_of, namespace per term,
    alt_id -> primary id remapping, names/definitions for text features."""

    def __init__(self, obo_path: str | Path):
        self.obo_path = str(obo_path)
        self.parents: Dict[str, List[str]] = {}
        self.namespace: Dict[str, str] = {}
        self.name: Dict[str, str] = {}
        self.definition: Dict[str, str] = {}
        self.alt_to_primary: Dict[str, str] = {}
        self.obsolete: Set[str] = set()
        self._parse()
        self._ancestor_cache: Dict[str, frozenset] = {}
        n_edges = sum(len(p) for p in self.parents.values())
        per_ns = defaultdict(int)
        for ns in self.namespace.values():
            per_ns[ns] += 1
        log("go_ontology", f"loaded {len(self.parents)} live terms, {n_edges} is_a/part_of edges, "
                           f"{len(self.alt_to_primary)} alt_ids, {len(self.obsolete)} obsolete; per namespace {dict(per_ns)}")

    def _parse(self) -> None:
        cur: dict = {}
        in_term = False

        def flush():
            if not cur.get("id"):
                return
            tid = cur["id"]
            if cur.get("obsolete"):
                self.obsolete.add(tid)
                return
            self.parents[tid] = cur.get("parents", [])
            self.namespace[tid] = NAMESPACES.get(cur.get("namespace", ""), "")
            self.name[tid] = cur.get("name", "")
            self.definition[tid] = cur.get("def", "")
            for alt in cur.get("alt_ids", []):
                self.alt_to_primary[alt] = tid

        with open(self.obo_path) as f:
            for raw in f:
                line = raw.strip()
                if line.startswith("["):
                    if in_term:
                        flush()
                    in_term = line == "[Term]"
                    cur = {}
                    continue
                if not in_term or ": " not in line:
                    continue
                key, val = line.split(": ", 1)
                if key == "id":
                    cur["id"] = val
                elif key == "name":
                    cur["name"] = val
                elif key == "namespace":
                    cur["namespace"] = val
                elif key == "def":
                    cur["def"] = val.split('"')[1] if '"' in val else val
                elif key == "alt_id":
                    cur.setdefault("alt_ids", []).append(val)
                elif key == "is_a":
                    cur.setdefault("parents", []).append(val.split()[0])
                elif key == "relationship" and val.startswith("part_of "):
                    cur.setdefault("parents", []).append(val.split()[1])
                elif key == "is_obsolete" and val == "true":
                    cur["obsolete"] = True
            if in_term:
                flush()

    def canonical(self, term: str) -> str | None:
        """Map alt_ids to their primary id; None for obsolete/unknown terms."""
        if term in self.parents:
            return term
        return self.alt_to_primary.get(term)

    def ancestors(self, term: str) -> frozenset:
        """All ancestors of `term` including itself (true-path closure)."""
        hit = self._ancestor_cache.get(term)
        if hit is not None:
            return hit
        out = {term}
        stack = [term]
        while stack:
            t = stack.pop()
            for p in self.parents.get(t, ()):
                if p not in out:
                    out.add(p)
                    stack.append(p)
        fz = frozenset(out)
        self._ancestor_cache[term] = fz
        return fz

    def propagate(self, terms: Iterable[str]) -> Set[str]:
        out: Set[str] = set()
        for t in terms:
            c = self.canonical(t)
            if c is not None:
                out |= self.ancestors(c)
        return out

    def split_by_namespace(self, terms: Iterable[str]) -> Dict[str, List[str]]:
        out = {"BPO": [], "MFO": [], "CCO": []}
        for t in terms:
            ns = self.namespace.get(t)
            if ns in out:
                out[ns].append(t)
        return out

    def compute_ia(self, annotation_sets: List[Set[str]]) -> Dict[str, float]:
        """IA(t) = -log2( n(t) / n(Pa(t) all annotated) ) over propagated
        training annotation sets. Roots get IA=0. Terms never seen get 0
        (they cannot be predicted from training data anyway)."""
        rows_of: Dict[str, List[int]] = defaultdict(list)
        for i, s in enumerate(annotation_sets):
            for t in s:
                rows_of[t].append(i)
        row_sets = {t: np.asarray(r, dtype=np.int64) for t, r in rows_of.items()}
        ia: Dict[str, float] = {}
        for t, rows_t in row_sets.items():
            parents = self.parents.get(t)
            if not parents:
                ia[t] = 0.0
                continue
            # n(all parents annotated) = |intersection of the parents' row sets|
            inter = None
            for p in parents:
                rp = row_sets.get(p)
                if rp is None:
                    inter = np.empty(0, dtype=np.int64)
                    break
                inter = rp if inter is None else np.intersect1d(inter, rp, assume_unique=True)
            denom = len(inter)
            n = len(rows_t)
            ia[t] = float(-np.log2(n / denom)) if denom > 0 and n <= denom else 0.0
        vals = np.array(list(ia.values()))
        log("go_ontology", f"IA computed for {len(ia)} terms: mean={vals.mean():.3f} max={vals.max():.3f} "
                           f"frac_zero={np.mean(vals == 0):.3f}")
        return ia
