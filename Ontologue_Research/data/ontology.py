"""Ontology helpers for topological hierarchy refinement."""
from __future__ import annotations

import numpy as np


def immediate_parents_from_closure(go, only: set[int] | None = None) -> list[tuple[int, ...]]:
    """Derive immediate parents from PFA transitive closure matrix A."""
    A = go.A.tocsr()
    n = A.shape[0]
    parents: list[tuple[int, ...]] = [() for _ in range(n)]
    targets = sorted(only) if only is not None else range(n)
    for i in targets:
        row = A.indices[A.indptr[i] : A.indptr[i + 1]]
        anc = [int(j) for j in row if int(j) != i]
        if not anc:
            continue
        anc_sets = {}
        for k in anc:
            anc_sets[k] = set(int(x) for x in A.indices[A.indptr[k] : A.indptr[k + 1]])
        imm = []
        for j in anc:
            if any(j in anc_sets[k] and j != k for k in anc if k != j):
                continue
            imm.append(j)
        parents[i] = tuple(sorted(imm))
    return parents


def topological_order(parents: list[tuple[int, ...]]) -> list[int]:
    n = len(parents)
    indeg = [0] * n
    children = [[] for _ in range(n)]
    for i, ps in enumerate(parents):
        for p in ps:
            children[p].append(i)
            indeg[i] += 1
    queue = [i for i, d in enumerate(indeg) if d == 0]
    order = []
    while queue:
        i = queue.pop()
        order.append(i)
        for j in children[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                queue.append(j)
    if len(order) != n:
        raise ValueError("Ontology cycle while building topological order")
    return order


def remap_topo(terms, parents, order):
    old_to_new = {old: new for new, old in enumerate(order)}
    new_terms = [terms[i] for i in order]
    new_parents = [tuple(sorted(old_to_new[p] for p in parents[old])) for old in order]
    index = {t: i for i, t in enumerate(new_terms)}
    return new_terms, new_parents, index


def build_topo_ontology(go, keep_term_ids: set[str] | None = None):
    """Build a topologically ordered parent list.

    If keep_term_ids is set, restrict to those terms plus all ancestors so
    hierarchy caps remain well-defined (required for HierarchyRefinement).
    """
    if keep_term_ids is not None:
        A = go.A.tocsr()
        keep_set: set[int] = set()
        for t in keep_term_ids:
            i = go.idx.get(t)
            if i is None:
                continue
            keep_set.add(i)
            keep_set.update(int(j) for j in A.indices[A.indptr[i] : A.indptr[i + 1]])
        parents_go = immediate_parents_from_closure(go, only=keep_set)
        keep = sorted(keep_set)
        old_to_sub = {old: new for new, old in enumerate(keep)}
        parents = []
        for old in keep:
            parents.append(tuple(sorted(old_to_sub[p] for p in parents_go[old] if p in old_to_sub)))
        terms = [go.terms[i] for i in keep]
        order = topological_order(parents)
        terms, parents, index = remap_topo(terms, parents, order)
        order_from_go = [keep[i] for i in order]
    else:
        parents_go = immediate_parents_from_closure(go)
        order = topological_order(parents_go)
        terms, parents, index = remap_topo(list(go.terms), parents_go, order)
        order_from_go = order
    depths = np.array([go.depth[go.idx[t]] for t in terms], dtype=np.float32)
    ia = np.array([float(go.ia[go.idx[t]]) for t in terms], dtype=np.float32)
    ns = np.array([int(go.ns[go.idx[t]]) for t in terms], dtype=np.int16)
    return {
        "terms": terms,
        "parents": parents,
        "index": index,
        "depths": depths,
        "ia": ia,
        "ns": ns,
        "order_from_go": order_from_go,
    }
