"""FAISS HNSW index over L2-normalized ESM pooled embeddings (RAPM-style)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


class FaissHNSWIndex:
    """Approximate nearest neighbors for protein embeddings.

    Uses inner-product on L2-normalized vectors (= cosine). Tunables follow
    common protein-FAISS practice: M in 16..64, efConstruction ~ 200.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        ids: Sequence[str],
        *,
        M: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ):
        import faiss

        X = np.asarray(embeddings, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError(f"embeddings must be 2D, got {X.shape}")
        if X.shape[0] != len(ids):
            raise ValueError("embeddings / ids length mismatch")

        faiss.normalize_L2(X)
        self._ids = list(ids)
        self._dim = X.shape[1]
        self._index = faiss.IndexHNSWFlat(self._dim, int(M), faiss.METRIC_INNER_PRODUCT)
        self._index.hnsw.efConstruction = int(ef_construction)
        self._index.add(X)
        self._index.hnsw.efSearch = int(ef_search)
        print(
            f"[FaissHNSWIndex] n={X.shape[0]} dim={self._dim} "
            f"M={M} efC={ef_construction} efS={ef_search}",
            flush=True,
        )

    @classmethod
    def from_pooled_dir(
        cls,
        embed_dir: Path,
        *,
        M: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> "FaissHNSWIndex":
        import json

        embed_dir = Path(embed_dir)
        pooled = np.load(embed_dir / "pooled.npy")
        ids_path = embed_dir / "ids.json"
        if ids_path.exists():
            ids = json.loads(ids_path.read_text())
        else:
            ids = [str(i) for i in range(pooled.shape[0])]
        print(f"[FaissHNSWIndex] loading {embed_dir} pooled={pooled.shape}", flush=True)
        return cls(
            pooled, ids, M=M, ef_construction=ef_construction, ef_search=ef_search,
        )

    @property
    def ids(self) -> List[str]:
        return list(self._ids)

    def search(
        self,
        query: np.ndarray,
        *,
        top_k: int = 20,
    ) -> List[Tuple[int, float]]:
        """Return list of (db_row_index, cosine_sim)."""
        import faiss

        q = np.asarray(query, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        faiss.normalize_L2(q)
        k = min(int(top_k), len(self._ids))
        sims, idxs = self._index.search(q, k)
        out: List[Tuple[int, float]] = []
        for j, s in zip(idxs[0].tolist(), sims[0].tolist()):
            if j < 0:
                continue
            out.append((int(j), float(s)))
        return out

    def search_batch(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 20,
    ) -> List[List[Tuple[int, float]]]:
        import faiss

        Q = np.asarray(queries, dtype=np.float32)
        faiss.normalize_L2(Q)
        k = min(int(top_k), len(self._ids))
        sims, idxs = self._index.search(Q, k)
        batch = []
        for row_i, row_s in zip(idxs, sims):
            hits = []
            for j, s in zip(row_i.tolist(), row_s.tolist()):
                if j < 0:
                    continue
                hits.append((int(j), float(s)))
            batch.append(hits)
        return batch

    def save(self, path: Path) -> None:
        import faiss
        import json

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "hnsw.faiss"))
        (path / "ids.json").write_text(json.dumps(self._ids))
        print(f"[FaissHNSWIndex] wrote {path}", flush=True)

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        ef_search: int = 64,
    ) -> "FaissHNSWIndex":
        import faiss
        import json

        path = Path(path)
        obj = object.__new__(cls)
        obj._index = faiss.read_index(str(path / "hnsw.faiss"))
        obj._index.hnsw.efSearch = int(ef_search)
        obj._ids = json.loads((path / "ids.json").read_text())
        obj._dim = obj._index.d
        print(
            f"[FaissHNSWIndex] loaded {path} n={len(obj._ids)} dim={obj._dim}",
            flush=True,
        )
        return obj
