"""LangGraph RAG refine arm for sparse-homology (blind) proteins.

Design (plan Phase 3 — NOT the failed prompt-homolog ForwardHead RAG):
  retrieve → grade → refine scores

Tools (deterministic, no LLM required for metric path):
  1. InterPro2GO map (GOLabeler / go-agent style domain→GO evidence)
  2. GO name/definition lexical retrieve (GORetriever / ProtNote spirit)
  3. Optional taxon-constrained term filter (stub-ready)

Output: score matrix R_RAG that *updates* base neural scores — never replaces
knn on dense proteins (router skips RAG there).

LangGraph StateGraph when available; falls back to linear pipeline if import fails.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypedDict

import numpy as np

DEFAULT_INTERPRO2GO = Path(
    "/home/aj0486@students.ad.unt.edu/PFA/cafa6/data/grounding/interpro2go.tsv"
)


class RAGState(TypedDict, total=False):
    protein_id: str
    interpro_ids: List[str]
    query_text: str
    retrieved: List[Dict[str, Any]]
    graded: List[Dict[str, Any]]
    term_boosts: Dict[str, float]  # GO:xxxx → confidence in [0,1]


@dataclass
class GOCorpus:
    """In-memory GO text index for lexical retrieve."""
    vocab: List[str]
    term_to_idx: Dict[str, int]
    texts: List[str]
    vectorizer: Any = None
    matrix: Any = None  # sparse TF-IDF

    @classmethod
    def build(
        cls,
        vocab: Sequence[str],
        names: Dict[str, str],
        defs: Dict[str, str],
    ) -> "GOCorpus":
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = []
        for t in vocab:
            name = (names.get(t) or "").strip()
            definition = (defs.get(t) or "").strip()
            if name and definition:
                texts.append(f"{name}: {definition}")
            else:
                texts.append(name or definition or t)
        print(f"[rag_langgraph] building GO TF-IDF corpus n_terms={len(vocab)}", flush=True)
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            max_features=80_000,
            sublinear_tf=True,
            stop_words="english",
        )
        X = vec.fit_transform(texts)
        return cls(
            vocab=list(vocab),
            term_to_idx={t: i for i, t in enumerate(vocab)},
            texts=texts,
            vectorizer=vec,
            matrix=X,
        )

    def retrieve(self, query: str, top_k: int = 32) -> List[Dict[str, Any]]:
        if not query or not query.strip():
            return []
        q = self.vectorizer.transform([query])
        # cosine via dot (TF-IDF L2-normalized by default? sklearn Tfidf is not L2 by default)
        from sklearn.preprocessing import normalize

        qn = normalize(q)
        xn = normalize(self.matrix)
        sims = (xn @ qn.T).toarray().ravel()
        if top_k >= len(sims):
            idxs = np.argsort(-sims)
        else:
            idxs = np.argpartition(-sims, top_k)[:top_k]
            idxs = idxs[np.argsort(-sims[idxs])]
        out = []
        for i in idxs:
            s = float(sims[i])
            if s <= 0:
                continue
            out.append({
                "go_id": self.vocab[int(i)],
                "score": s,
                "source": "go_def_tfidf",
                "text": self.texts[int(i)][:160],
            })
        return out


def load_interpro2go(path: Path = DEFAULT_INTERPRO2GO) -> Dict[str, List[str]]:
    """IPRxxxxx → [GO:...] map."""
    path = Path(path)
    mapping: Dict[str, List[str]] = {}
    if not path.exists():
        print(f"[rag_langgraph] WARN interpro2go missing: {path}", flush=True)
        return mapping
    with path.open() as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            ipr, go = parts[0].strip(), parts[1].strip()
            if not ipr.startswith("IPR") or not go.startswith("GO:"):
                continue
            mapping.setdefault(ipr, []).append(go)
    print(f"[rag_langgraph] InterPro2GO loaded: {len(mapping)} domains from {path}", flush=True)
    return mapping


def tool_interpro2go(
    interpro_ids: Sequence[str],
    ipr2go: Dict[str, List[str]],
    *,
    conf: float = 0.55,
) -> List[Dict[str, Any]]:
    hits = []
    for ipr in interpro_ids or []:
        for go in ipr2go.get(ipr, []):
            hits.append({
                "go_id": go,
                "score": conf,
                "source": "interpro2go",
                "evidence": ipr,
            })
    return hits


def tool_go_def_retrieve(
    corpus: GOCorpus,
    query_text: str,
    *,
    top_k: int = 24,
) -> List[Dict[str, Any]]:
    return corpus.retrieve(query_text, top_k=top_k)


def grade_docs(retrieved: List[Dict[str, Any]], *, min_score: float = 0.05) -> List[Dict[str, Any]]:
    """Confidence bins: interpro2go high; TF-IDF scaled; drop near-zero."""
    graded = []
    for doc in retrieved:
        src = doc.get("source")
        s = float(doc.get("score", 0.0))
        if src == "interpro2go":
            conf = min(0.85, max(0.4, s))
            grade = "high"
        else:
            # TF-IDF cosine typically small; rescale
            conf = float(np.clip(s * 2.5, 0.0, 0.65))
            grade = "med" if conf >= 0.15 else "low"
        if conf < min_score:
            continue
        graded.append({**doc, "confidence": conf, "grade": grade})
    # dedupe by go_id keeping max confidence
    best: Dict[str, Dict[str, Any]] = {}
    for g in graded:
        gid = g["go_id"]
        if gid not in best or g["confidence"] > best[gid]["confidence"]:
            best[gid] = g
    out = sorted(best.values(), key=lambda x: -x["confidence"])
    return out


def graded_to_boosts(graded: List[Dict[str, Any]], *, top_n: int = 64) -> Dict[str, float]:
    boosts = {}
    for g in graded[:top_n]:
        boosts[g["go_id"]] = float(g["confidence"])
    return boosts


def apply_term_boosts(
    base_scores: np.ndarray,
    vocab: Sequence[str],
    boosts: Dict[str, float],
    *,
    strength: float = 0.40,
) -> np.ndarray:
    """Score refine: P' = clip(P + strength * conf) for retrieved terms only.

    Does not dump homolog GO lists into a prompt — additive evidence on scores.
    """
    out = np.array(base_scores, dtype=np.float32, copy=True)
    if not boosts:
        return out
    index = {t: j for j, t in enumerate(vocab)}
    n_hit = 0
    for go, conf in boosts.items():
        j = index.get(go)
        if j is None:
            continue
        out[..., j] = np.clip(out[..., j] + strength * float(conf), 0.0, 1.0)
        n_hit += 1
    return out


def build_rag_graph(corpus: GOCorpus, ipr2go: Dict[str, List[str]]):
    """Compile LangGraph StateGraph: retrieve → grade → refine."""
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as e:
        print(f"[rag_langgraph] langgraph unavailable ({e}); using linear fallback", flush=True)
        return None

    def retrieve_node(state: RAGState) -> RAGState:
        docs = []
        docs.extend(tool_interpro2go(state.get("interpro_ids") or [], ipr2go))
        q = state.get("query_text") or ""
        docs.extend(tool_go_def_retrieve(corpus, q, top_k=24))
        return {**state, "retrieved": docs}

    def grade_node(state: RAGState) -> RAGState:
        graded = grade_docs(state.get("retrieved") or [])
        return {**state, "graded": graded, "term_boosts": graded_to_boosts(graded)}

    def refine_node(state: RAGState) -> RAGState:
        # boosts already set; refine applied outside when writing score matrix
        return state

    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("refine", refine_node)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_edge("grade", "refine")
    g.add_edge("refine", END)
    app = g.compile()
    print("[rag_langgraph] StateGraph compiled: retrieve→grade→refine", flush=True)
    return app


def run_rag_one(
    *,
    protein_id: str,
    interpro_ids: Sequence[str],
    query_text: str,
    corpus: GOCorpus,
    ipr2go: Dict[str, List[str]],
    graph=None,
) -> Dict[str, float]:
    """Return term_boosts for one protein."""
    state: RAGState = {
        "protein_id": protein_id,
        "interpro_ids": list(interpro_ids or []),
        "query_text": query_text or "",
    }
    if graph is not None:
        out = graph.invoke(state)
        return dict(out.get("term_boosts") or {})
    # linear fallback
    docs = []
    docs.extend(tool_interpro2go(state["interpro_ids"], ipr2go))
    docs.extend(tool_go_def_retrieve(corpus, state["query_text"], top_k=24))
    graded = grade_docs(docs)
    return graded_to_boosts(graded)


def interpro2go_prior_matrix(
    interpro_lists: Sequence[Sequence[str]],
    vocab: Sequence[str],
    ipr2go: Optional[Dict[str, List[str]]] = None,
    *,
    conf: float = 0.55,
    ipr2go_path: Path = DEFAULT_INTERPRO2GO,
) -> np.ndarray:
    """GOLabeler-style InterPro2GO prior (N × T) — named sparse-homology arm.

    Soft evidence: P[i,j] = conf if any InterPro on protein i maps to vocab[j].
    """
    if ipr2go is None:
        ipr2go = load_interpro2go(Path(ipr2go_path))
    index = {t: j for j, t in enumerate(vocab)}
    n, t = len(interpro_lists), len(vocab)
    P = np.zeros((n, t), dtype=np.float32)
    n_hit = 0
    for i, iprs in enumerate(interpro_lists):
        cols = set()
        for ipr in iprs or []:
            for go in ipr2go.get(ipr, []):
                j = index.get(go)
                if j is not None:
                    cols.add(j)
        if cols:
            n_hit += 1
            for j in cols:
                P[i, j] = conf
    print(
        f"[rag_langgraph] InterPro2GO prior: n={n} vocab={t} "
        f"proteins_with_mapped_GO={n_hit} conf={conf}",
        flush=True,
    )
    return P


def fuse_neural_ipr(
    S_neural: np.ndarray,
    S_ipr: np.ndarray,
    *,
    mode: str = "max",
    mix: float = 0.35,
) -> np.ndarray:
    """Fuse HPSA with InterPro2GO prior on blind rows (caller masks)."""
    S_neural = np.asarray(S_neural, dtype=np.float32)
    S_ipr = np.asarray(S_ipr, dtype=np.float32)
    if mode == "max":
        return np.maximum(S_neural, S_ipr).astype(np.float32)
    if mode == "mix":
        lam = float(np.clip(mix, 0.0, 1.0))
        return ((1.0 - lam) * S_neural + lam * S_ipr).astype(np.float32)
    raise ValueError(f"unknown fuse mode={mode!r}")


def build_rag_score_matrix(

    *,
    base_P: np.ndarray,
    vocab: Sequence[str],
    protein_ids: Sequence[str],
    interpro_lists: Sequence[Sequence[str]],
    query_texts: Sequence[str],
    names: Dict[str, str],
    defs: Dict[str, str],
    row_mask: Optional[np.ndarray] = None,
    ipr2go_path: Path = DEFAULT_INTERPRO2GO,
    strength: float = 0.40,
) -> Tuple[np.ndarray, dict]:
    """Build R_RAG for all rows; only rows with row_mask=True are refined.

    Returns (P_rag, meta). Non-masked rows copy base_P unchanged.
    """
    base_P = np.asarray(base_P, dtype=np.float32)
    n, t = base_P.shape
    assert len(protein_ids) == n
    mask = np.ones(n, dtype=bool) if row_mask is None else np.asarray(row_mask, dtype=bool)

    corpus = GOCorpus.build(vocab, names, defs)
    ipr2go = load_interpro2go(Path(ipr2go_path))
    graph = build_rag_graph(corpus, ipr2go)

    out = np.array(base_P, copy=True)
    n_refined = 0
    n_boosts = 0
    for i in np.where(mask)[0]:
        boosts = run_rag_one(
            protein_id=protein_ids[i],
            interpro_ids=interpro_lists[i] if i < len(interpro_lists) else [],
            query_text=query_texts[i] if i < len(query_texts) else "",
            corpus=corpus,
            ipr2go=ipr2go,
            graph=graph,
        )
        if boosts:
            out[i] = apply_term_boosts(out[i], vocab, boosts, strength=strength)
            n_boosts += len(boosts)
            n_refined += 1
        if (n_refined + 1) % 50 == 0:
            print(f"[rag_langgraph] refined {n_refined} blind rows...", flush=True)

    meta = {
        "n_rows": int(n),
        "n_masked": int(mask.sum()),
        "n_refined": int(n_refined),
        "mean_boosts_per_refined": float(n_boosts / max(n_refined, 1)),
        "strength": strength,
        "langgraph": graph is not None,
        "interpro2go_domains": len(ipr2go),
    }
    print(f"[rag_langgraph] build_rag_score_matrix meta={json.dumps(meta)}", flush=True)
    return out, meta
