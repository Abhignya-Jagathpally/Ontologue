"""GO definition text index — TF-IDF baseline + optional dense E5/FAISS."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np


class GOTextIndex:
    """Retrieve GO terms by lexical (or dense) similarity to a query string.

    Default backend is char/word TF-IDF (fast, no extra deps). When an E5
    embedding matrix is supplied, uses FAISS HNSW over term vectors instead.
    """

    def __init__(
        self,
        vocab: Sequence[str],
        names: Mapping[str, str],
        defs: Mapping[str, str],
        *,
        dense_embeddings: np.ndarray | None = None,
    ):
        self.vocab = list(vocab)
        self.texts = [
            self._text(t, names, defs) for t in self.vocab
        ]
        self._dense = None
        self._vectorizer = None
        self._matrix = None

        if dense_embeddings is not None:
            from ontologue_goalpha.rag.faiss_index import FaissHNSWIndex

            X = np.asarray(dense_embeddings, dtype=np.float32)
            if X.shape[0] != len(self.vocab):
                raise ValueError("dense_embeddings rows != vocab size")
            self._dense = FaissHNSWIndex(X, self.vocab, M=16, ef_search=32)
            print(f"[GOTextIndex] dense FAISS over {len(self.vocab)} GO terms", flush=True)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize

            print(f"[GOTextIndex] TF-IDF over {len(self.vocab)} GO terms", flush=True)
            self._vectorizer = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=1,
                max_features=80_000,
                sublinear_tf=True,
                stop_words="english",
            )
            X = self._vectorizer.fit_transform(self.texts)
            self._matrix = normalize(X)

    @staticmethod
    def _text(term: str, names: Mapping[str, str], defs: Mapping[str, str]) -> str:
        name = (names.get(term) or "").strip()
        definition = (defs.get(term) or "").strip()
        if name and definition:
            return f"{name}: {definition}"
        return name or definition or term

    def retrieve(self, query: str, *, top_k: int = 24) -> List[Dict[str, Any]]:
        if not query or not query.strip():
            return []
        if self._dense is not None:
            # dense path expects a query embedding — caller should use retrieve_dense
            raise RuntimeError("use retrieve_dense for E5/FAISS GO index")
        from sklearn.preprocessing import normalize

        q = normalize(self._vectorizer.transform([query]))
        sims = (self._matrix @ q.T).toarray().ravel()
        k = min(top_k, len(sims))
        idxs = np.argpartition(-sims, k)[:k]
        idxs = idxs[np.argsort(-sims[idxs])]
        out = []
        for i in idxs:
            s = float(sims[i])
            if s <= 0:
                continue
            out.append({
                "go_id": self.vocab[int(i)],
                "score": s,
                "source": "go_tfidf",
                "text": self.texts[int(i)][:160],
            })
        return out

    def retrieve_dense(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 24,
    ) -> List[Dict[str, Any]]:
        if self._dense is None:
            raise RuntimeError("dense index not built")
        hits = self._dense.search(query_embedding, top_k=top_k)
        out = []
        for j, s in hits:
            if s <= 0:
                continue
            out.append({
                "go_id": self.vocab[j],
                "score": float(s),
                "source": "go_e5_hnsw",
                "text": self.texts[j][:160],
            })
        return out
