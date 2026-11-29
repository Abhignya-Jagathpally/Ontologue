# Multi-metric model bars + RAG / vector-DB research

**Date:** 2026-11-28  
**Status:** research note (optimizations ranked for next implement)

---

## 1. What we report vs what goal.md demands

| Metric (goal.md triangulation) | On knn dense floor | On best primary (iter7) | Claim gate today |
|---|---|---|---|
| IA-Fw (cafaeval) | yes (fast IA on floor) | **0.7051** | **only this** |
| Fmax | yes (per NS / bin) | **not re-run** | missing |
| Smin | skipped (speed) | missing | missing |
| AUPR / AUC / MCC | skipped (O(n·T) cost) | missing | missing |

**Gap:** claim narrative is IA-Fw-only. Fair “rest of models” comparison needs the full suite on the **same** locked split + scorer, or honest protocol footnotes when citing published numbers.

---

## 2. Cross-model comparison (protocol-aware)

Numbers below are **not** interchangeable across papers (different OBO/IA/test sets). Use as *bars with caveats*, not as apples-to-apples unless re-scored.

### On our locked split (`bioreason-pro-test-data`, cafaeval IA-Fw mean)

| System | IA-Fw | Notes |
|---|---|---|
| **Ontologue-v2 iter7** (LoRA Ph + LTR) | **0.7051** | MFO 0.738 / BPO 0.642 / CCO 0.735 |
| Internal knn_sharp alone | ~0.697–0.700 | same scorer |
| Iter1 InterLabelGO+ | ~0.7006 | prior best primary before LTR |
| GO-GPT beam (published bar we track) | **0.6866** | we beat this under our scorer |
| HiGO-R2 (claim bar) | **0.7178** | still −0.0127 |

### External / other protocols (do **not** claim win from these alone)

| System | Metric cited | Value | Caveat |
|---|---|---|---|
| HiGO-R2 knn alone (PFA TV2) | IA-w | ~0.7206 | different OBO/IA — parity probe only |
| CAFA5 Kaggle wFmax leaders (ProtBoost / StarFunc) | IA-w Fmax | ~0.58 / ~0.56 | **CAFA5 NK/LK temporal**; not our split |
| GOAnnotator (SP2024 lit) | avg wFmax | ~0.503 | literature AFP setting |
| NetGO (older temporal) | Fmax MF/BP/CC | 0.631 / 0.341 / 0.674 | different era/data |
| GOLabeler (same NetGO table) | Fmax | 0.630 / 0.321 / 0.668 | component lineage for LTR |

**Action for fair multi-metric board:** dump Fmax/Smin/AUPR/AUC/MCC for `{knn, HPSA, IL, iter7 LTR}` on locked test under one script; put GO-GPT / HiGO only as bars with protocol tags.

---

## 3. Does our RAG use a vector DB?

**No.** Current `pipeline/rag_langgraph.py`:

| Component | What it is | Vector DB? |
|---|---|---|
| InterPro2GO tool | flat TSV map → soft prior | no |
| GOCorpus | sklearn **TF-IDF** sparse matrix, cosine via dense matmul | no |
| LangGraph | retrieve → grade → refine StateGraph | orchestration only |
| Output | additive score boosts on blind rows | score arm, not LLM prompt dump |

That is why RAG ≈ null vs HPSA on blind: InterPro tokens as query + bag-of-words GO defs is a weak retrieval signal; no ESM/HNSW neighbors, no BM25+cross-encoder, no literature index.

---

## 4. Best-in-literature RAG designs (what to copy)

### A. RAPM (EMNLP 2025) — dual index (preferred spine for *our* metric path)

- Knowledge base: `[protein, annotation]` tuples (InterPro / EC-GO / Mol-Instructions style)
- **Index 1:** inverted **k-mer** sequence search  
- **Index 2:** **ESM-2 embeddings + HNSW**  
- Fuse: \(s = \alpha\,\mathrm{sim}_{seq} + (1-\alpha)\,\mathrm{sim}_{emb}\) (paper α=0.5)  
- Return **[confidence, annotation]** bins (High/Mid/Low) — *not* raw homolog GO dumps into a generative head  
- Aggregate mean embedding per shared annotation label for breadth  

→ Aligns with our failed prompt-RAG lesson: refine **scores**, don’t stuff homolog lists into ForwardHead.

### B. GORetriever / GOAnnotator (ZhuLab; CAFA5 lit lineage)

- Stage 1: BM25 over protein descriptions / literature  
- Stage 2: **cross-encoder rerank** (GO def ↔ protein/lit text)  
- GOAnnotator: hybrid FIR+FGR + PubRetriever; TrEMBL-aware (critical for A0A-heavy test)  
- Best as **conditional** arm where UniProt text / PubMed exists; time-cut docs (GOAlpha A6)

### C. GO label-side semantic index (ProtNote / STAR-GO / E5)

- Embed GO name+def once (we already bake E5 into HPSA term init)  
- Query with protein InterPro text **or** ESM-conditioned text  
- HNSW/FAISS over ~28k GO terms is tiny — cheap win vs rebuilding TF-IDF every NS

---

## 5. Vector DB / ANN stack — ranked for Ontologue-v2

| Rank | Choice | Why | When |
|---|---|---|---|
| **1** | **FAISS IndexHNSWFlat (IP)** + L2-normalize ESM | Fastest offline research; fits train (~123k) in RAM; protein FAISS practice uses M=16–64, efConstruction≈200, efSearch tuned for recall@k | Default for RAPM-style protein→annotation retrieve |
| **2** | **FAISS IVF+PQ** | If index grows to UniProt-scale millions | Scale-out later |
| **3** | **Qdrant** | Filtered HNSW *during* traversal (taxon / NS / time-cut / SwissProt vs TrEMBL payload) | When species-matched LTR + metadata filters matter |
| **4** | Chroma | Fine for prototype GO-def index only | Not for 100k+ protein ESM index |
| Avoid as primary | Pinecone-only cloud | Extra dependency; no scientific need yet | — |

**Dual index (mandatory optimization):** keep **DIAMOND/MMseqs** (or k-mer) for local homology *plus* ESM-HNSW for remote/no_hit — same α-mix as RAPM. We already have DIAMOND knn_sharp; missing piece is the **embedding HNSW** arm feeding score refine on blind/mid.

**GO text index:** FAISS/HNSW over E5(GO def) or BM25+E5 hybrid (GOAnnotator spirit); cross-encoder rerank only on top-50 (expensive, blind-only).

**Quantization:** scalar/PQ when memory binds; for 123k × 480–1280d, full HNSW is fine.

**Time-cut / leakage:** index **train(+val) annotations and docs only**; never test literature dated after split lock.

**Confidence bins:** map retrieval score → High/Mid/Low → fixed boost strengths (RAPM) instead of free-form LLM text on the metric path.

---

## 6. Recommended implement order (next code)

1. **Persist multi-metric board** for knn / IL / iter7 (Fmax, Smin, AUPR, AUC, MCC + IA) — closes the “other metrics” hole.  
2. **FAISS HNSW over train pooled ESM** (reuse iter3 embeds) → retrieve top-k train proteins → transfer GO prior (RAPM-lite score arm) on blind.  
3. **E5/FAISS GO-def index** replace TF-IDF in `GOCorpus`.  
4. Optional: BM25 UniProt description index + cross-encoder rerank (GOAnnotator) for proteins with text.  
5. Optional: Qdrant when taxon filters for species-matched LTR are live.

Kill criteria unchanged: ge80 IA drop ≤0.005 vs knn; blind IA-Fw δ ≥ +0.05 vs knn.
