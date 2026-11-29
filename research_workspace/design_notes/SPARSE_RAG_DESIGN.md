# Sparse homology + LangGraph RAG

**Status:** implemented smoke path (`pipeline/sparse_router.py`, `pipeline/rag_langgraph.py`, `scripts/smoke_sparse_rag.py`)

## Pre-registered criteria

| Criterion | Threshold |
|---|---|
| Blind IA-Fw δ vs knn on `no_hit∪<30` | ≥ **+0.05** |
| Dense ge80 family IA drop vs knn | ≤ **0.005** |

## Router

```
dense (100 / 95-99.9 / 80-95) → knn_sharp (HiGO floor)
mid                           → InterLabelGO+(knn, HPSA)
blind (no_hit / <30)          → (1-λ)·HPSA + λ·R_RAG
```

## LangGraph arm (not prompt-homolog RAG)

`retrieve → grade → refine` via `langgraph.StateGraph`:

1. **InterPro2GO tool** — domain → GO evidence (GOLabeler / go-agent style)
2. **GO def TF-IDF retrieve** — ProtNote / GORetriever lexical match on InterPro tokens as query
3. **Grade** — confidence bins; dedupe max conf per GO
4. **Refine** — additive score boost `P' = clip(P + strength·conf)` on retrieved terms only

Rejected prior design: stuffing homolog GO lists into ForwardHead prompts (Fmax 0.53→0.44).

## Artifacts

- Split lock: `.../phase1_goalpha_split_lock/`
- Dense floor: `.../phase1_goalpha_split_lock/knn_dense_floor.json`
- Smoke: `.../phase1_goalpha_sparse_rag/sparse_rag_smoke.json`
