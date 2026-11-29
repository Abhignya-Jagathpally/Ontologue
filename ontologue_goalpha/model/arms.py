"""Concrete evidence arms: homology, neural, InterPro2GO, retrieval prior."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ontologue_goalpha.model.base import EvidenceArm, ScoreMatrix


class MatrixArm(EvidenceArm):
    """Wrap a precomputed N x T probability matrix (knn, HPSA, etc.)."""

    def __init__(
        self,
        name: str,
        values: np.ndarray,
        protein_ids: Sequence[str],
        term_ids: Sequence[str],
    ):
        self.name = name
        self._scores = ScoreMatrix(values, protein_ids, term_ids, name=name)
        self._index = {pid: i for i, pid in enumerate(protein_ids)}

    def predict(self, protein_ids: Sequence[str], term_ids: Sequence[str]) -> ScoreMatrix:
        if list(term_ids) != list(self._scores.term_ids):
            raise ValueError(f"{self.name}: term vocab mismatch")
        rows = []
        for pid in protein_ids:
            i = self._index.get(pid)
            if i is None:
                raise KeyError(f"{self.name}: unknown protein_id={pid}")
            rows.append(self._scores.values[i])
        return ScoreMatrix(np.stack(rows, 0), protein_ids, term_ids, name=self.name)


class DomainEvidenceArm(EvidenceArm):
    """Domain → GO soft prior (InterPro2GO / GOLabeler lineage)."""

    name = "domain"

    def __init__(
        self,
        mapping: Mapping[str, List[str]],
        interpro_by_protein: Mapping[str, Sequence[str]],
        *,
        conf: float = 0.55,
    ):
        self.mapping = mapping
        self.interpro_by_protein = interpro_by_protein
        self.conf = float(conf)
        print(
            f"[DomainEvidenceArm] domains={len(mapping)} "
            f"proteins={len(interpro_by_protein)} conf={self.conf}",
            flush=True,
        )

    @classmethod
    def from_tsv(
        cls,
        path: Path,
        interpro_by_protein: Mapping[str, Sequence[str]],
        *,
        conf: float = 0.55,
    ) -> "DomainEvidenceArm":
        mapping: Dict[str, List[str]] = {}
        path = Path(path)
        with path.open() as f:
            _ = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                ipr, go = parts[0].strip(), parts[1].strip()
                if ipr.startswith("IPR") and go.startswith("GO:"):
                    mapping.setdefault(ipr, []).append(go)
        print(f"[DomainEvidenceArm] loaded {len(mapping)} domains from {path}", flush=True)
        return cls(mapping, interpro_by_protein, conf=conf)

    def predict(self, protein_ids: Sequence[str], term_ids: Sequence[str]) -> ScoreMatrix:
        index = {t: j for j, t in enumerate(term_ids)}
        P = np.zeros((len(protein_ids), len(term_ids)), dtype=np.float32)
        n_hit = 0
        for i, pid in enumerate(protein_ids):
            cols = set()
            for ipr in self.interpro_by_protein.get(pid, ()) or ():
                for go in self.mapping.get(ipr, ()):
                    j = index.get(go)
                    if j is not None:
                        cols.add(j)
            if cols:
                n_hit += 1
                for j in cols:
                    P[i, j] = self.conf
        print(
            f"[DomainEvidenceArm] predict n={len(protein_ids)} "
            f"with_mapped_GO={n_hit}",
            flush=True,
        )
        return ScoreMatrix(P, protein_ids, term_ids, name=self.name)


# Back-compat
InterPro2GOArm = DomainEvidenceArm


class NeighborTransferArm(EvidenceArm):
    """Transfer GO labels from FAISS-HNSW embedding neighbors (RAPM-lite).

    For each query, retrieve top-k train proteins by ESM cosine similarity and
    average their annotation vectors, weighted by similarity.
    """

    name = "neighbor_transfer"

    def __init__(
        self,
        retriever,
        train_labels: np.ndarray,
        train_ids: Sequence[str],
        term_ids: Sequence[str],
        query_embeddings: np.ndarray,
        query_ids: Sequence[str],
        *,
        top_k: int = 20,
        min_sim: float = 0.15,
    ):
        import scipy.sparse as sp

        self.retriever = retriever
        if sp.issparse(train_labels):
            self.train_labels = train_labels.tocsr().astype(np.float32)
            self._sparse = True
        else:
            self.train_labels = np.asarray(train_labels, dtype=np.float32)
            self._sparse = False
        self.train_ids = list(train_ids)
        self.term_ids = list(term_ids)
        self.query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
        self.query_ids = list(query_ids)
        self.q_index = {pid: i for i, pid in enumerate(query_ids)}
        self.top_k = int(top_k)
        self.min_sim = float(min_sim)
        if self.train_labels.shape[0] != len(train_ids):
            raise ValueError("train_labels / train_ids length mismatch")
        if self.train_labels.shape[1] != len(term_ids):
            raise ValueError("train_labels / term_ids width mismatch")
        print(
            f"[NeighborTransferArm] train={len(train_ids)} "
            f"queries={len(query_ids)} top_k={top_k} min_sim={min_sim} "
            f"sparse={self._sparse}",
            flush=True,
        )

    def _row(self, idx: int) -> np.ndarray:
        if self._sparse:
            return self.train_labels.getrow(idx).toarray().ravel()
        return self.train_labels[idx]

    def predict(self, protein_ids: Sequence[str], term_ids: Sequence[str]) -> ScoreMatrix:
        if list(term_ids) != self.term_ids:
            raise ValueError("term vocab mismatch")
        P = np.zeros((len(protein_ids), len(term_ids)), dtype=np.float32)
        n_used = 0
        for i, pid in enumerate(protein_ids):
            qi = self.q_index.get(pid)
            if qi is None:
                continue
            hits = self.retriever.search(self.query_embeddings[qi], top_k=self.top_k)
            if not hits:
                continue
            acc = np.zeros(len(term_ids), dtype=np.float64)
            wsum = 0.0
            for idx, sim in hits:
                if sim < self.min_sim:
                    continue
                acc += float(sim) * self._row(idx)
                wsum += float(sim)
            if wsum > 0:
                P[i] = (acc / wsum).astype(np.float32)
                n_used += 1
        print(
            f"[NeighborTransferArm] predict used_neighbors={n_used}/{len(protein_ids)}",
            flush=True,
        )
        return ScoreMatrix(np.clip(P, 0.0, 1.0), protein_ids, term_ids, name=self.name)


# Back-compat
RetrievalTransferArm = NeighborTransferArm


def fuse_max(a: ScoreMatrix, b: ScoreMatrix, name: str = "max_fuse") -> ScoreMatrix:
    if a.shape != b.shape:
        raise ValueError(f"fuse_max shape {a.shape} vs {b.shape}")
    return ScoreMatrix(
        np.maximum(a.values, b.values),
        a.protein_ids,
        a.term_ids,
        name=name,
    )


def fuse_mix(
    a: ScoreMatrix,
    b: ScoreMatrix,
    *,
    lam: float,
    name: str = "mix_fuse",
) -> ScoreMatrix:
    lam = float(np.clip(lam, 0.0, 1.0))
    return ScoreMatrix(
        (1.0 - lam) * a.values + lam * b.values,
        a.protein_ids,
        a.term_ids,
        name=name,
    )
