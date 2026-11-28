# Literature priority framework (binding for Phase I design)

**Date:** 2026-11-26  
**User caveat (binding):** Start from what is already in the pipeline. Treat the user-listed algorithms as a **priority shortlist only if they prove best-fit and add measurable value**—not as an automatic adoption list. Do **not** miss other ICML / ICLR / NeurIPS (+ sister venue) work from the **recent ~2 years** (first), then ~5 years, plus **foundational** papers and **pioneer-author** lines regardless of date. Narrow day-to-day search to **text↔protein / finetuning / GO ontology modeling** unless a paper clearly fixes a live failure mode.

Replaces the “only adopt from the shortlist” reading of `NAMED_ALGO_COMPONENT_ADOPTION.md`. That note remains a candidate ledger; **this file owns the ranking rules**.

---

## 0. Decision order (every proposed change)

```
1. What is ALREADY in Ontologue-v2 / GUARDRAILS / PFA / Ontologue-PK?
2. Does a candidate fix a NAMED live gap (A–G below) better than the incumbent?
3. Prefer components over full rewrites; kill-test vs mean-pool + TRIV-3 + knn_sharp.
4. User shortlist gets first LOOK, not first SLOT — win on fit, then adopt.
5. Venue sweep (2y → 5y) before claiming “nothing better exists.”
6. Foundational / pioneer constraints always apply (homology bar, CAFA metrics, GO true-path, IA).
```

**Live gaps (same IDs as adoption note):**  
A knn IA parity · B SwissProt→TrEMBL/A0A · C rare/long-tail GO · D neural vs homology · E GO↔sequence reverse · F hierarchy/semantics · G instruction/text2text path

---

## 1. Layer 0 — already there (start here; do not reinvent)

| In stack | Role | Do not replace with |
|---|---|---|
| HiGO-R2 `knn_sharp` (DIAMOND, T5_k50_g0_na) | Homology prior | From-scratch BLAST/kNN |
| Hard identity-bin blend (Ontologue-PK) | Non-learned fusion | Learned MoE/stacker |
| Frozen ESM2-35M + HPSA (+ MCM, InterPro, taxon, soft knn λ) | Neural arm | Random new head without kill test |
| GO name+def → `term_emb` (`label_text.py`) | ProtNote/TransFew-*style* component, just added | Blind second text encoder |
| cafaeval / Clark–Radivojac IA; true-path OBO | Metrics | Hand-rolled Fmax as claim |
| Mean-pool + TRIV-3 every eval | Discipline baselines | Skipping them |
| GUARDRAILS failures | Negative knowledge | Re-trying as-is |

Any new paper must say: **which row above it improves, and by what kill test.**

---

## 2. Layer 1 — user shortlist (fit-gated, not auto-adopt)

Look here first when scanning for components. **Adopt only if** (i) maps to a live gap, (ii) beats or complements Layer 0 on that gap, (iii) survives GUARDRAILS.

| Shortlist item | Likely fit | Gate before adopt | Status |
|---|---|---|---|
| ProtNote | C, F (label text) | vs STAR-GO / TransFew label encoder on rare-term Δ | **partially in** (`label_text`) — upgrade to E5 if Hub ok; kill-test vs random still required |
| TransFew | C, F | frequency experts + BioBERT+GCN vs text-only init | candidate |
| Prot2Text-V2 | G, E | H-SCALE+LoRA SFT; GO recovery must map to IA-Fmax | candidate (case → metric only if wins) |
| ProTranslator / BioTranslator / ProtST | E, C | reverse retrieval quality | candidate |
| InterLabelGO+ | D | dynamic \(w(\bar{ID})\) vs hard bins + HPSA λ | **fit TBD vs AltereGO score fusion** |
| Schmirler LoRA | D | LoRA(q,v,r=8) vs frozen; no DoRA | candidate |
| GORetriever / GOAnnotator | B | text/lit only where available; TrEMBL path | candidate |
| GO-GPT (data + hierarchy decoder) | F | **feature/hypothesis only** — not BioReason CoT metric product | data already; GO-GPT autoregressive hierarchy as optional prior |
| DeepGO* / NetGO / SPROF-GO / TALE / DPFunc / … | various | only components that clear GUARDRAILS | reference |

If a **non-shortlist** venue paper wins the same gate, **prefer that paper**.

---

## 3. Layer 2 — recent ~2 years (ICML / ICLR / NeurIPS + sister), prioritized

Sweep focus: text↔protein, instruction/finetune, ontology-semantic GO, hybrid homology↔neural. Structure-only papers enter only if they fix a live gap after measure-first (GUARDRAILS: ProstT5/contacts already failed).

### Strong contenders vs our gaps (must not miss)

| Paper / venue | Why it matters here | Component candidate | Gap | vs shortlist |
|---|---|---|---|---|
| **STAR-GO** (Bioinformatics 2026; btag146) | Hierarchically integrates **GO definition + ontology graph** embeddings; strong zero-shot / new GO | Replace or refine random/TF-IDF term queries with STAR-GO-style hierarchical semantic GO reps | C, F | May **beat** plain ProtNote text-only init |
| **S2DA-GO** (Front. Genet. 2026) | Gradient-decoupled cross-attn + semantic priors | Cross-attn protein↔GO semantics without full MoE | D, F | Alternative to TransFew cross-attn |
| **Prot2Text-V2** (NeurIPS 2025) | Align then instruction LoRA for function text | H-SCALE + projector + LoRA SFT | G | On shortlist — still must win IA path |
| **ProtCLIP** (2024/25) | Function-informed protein–text pretrain; large GO gains reported | Segment-aware / function-informed align | C, D | Compete with ProtST/ProtNote for text init |
| **HOPER** (2024) | Seq + biomedical text + PPI multimodal for **low-data** | Text+PPI fusion for rare / sparse labels | C, B | Compete with ProtNote for low-count terms |
| **AltereGO** (preprint 202x) | **Score-level** fusion of ESM2 / ProtT5 / Ankh (± ProstT5); embedding-level fusion worse | Prefer score-level multi-PLM fusion over learned embed fusion | D | Competes with InterLabelGO+ / hard blend philosophy |
| **Magneton** (ICLR 2026) | Substructure-tuning into PLMs; function gains | ectended sites/domains as **substructure-tune** signal (measure-first) | D, ectended | Not structure-GNN rewrite |
| **GO-GPT / BioReason-Pro** (bioRxiv 2026) | Autoregressive hierarchical GO; reasoning LLM separate | **GO-GPT hierarchical/cross-aspect modeling** as prior or distill target — **not** RL CoT as metric headline | F, A | Data already used; method ≠ reasoner product |
| **STELLA** (2025) | Multimodal LLM instruction tune for function description | Instruction templates / MMIT recipe | G | Sister to Prot2Text-V2 |
| **ProteinChat v2** (ICML 2025 listing) | Multimodal LLM PFP | Instruction interface pattern | G | Case-level |
| **InstructPLM-mu** (2025) | LoRA+adapter fusion recipes; more params ≠ better | Finetune recipe discipline | D | Supports Schmirler; refine PEFT protocol |
| **SaProt** (ICLR 2024) | Structure tokens | Only after structure-vs-seq measure | — | GUARDRAILS-gated |
| **ProtGO** (NeurIPS 2024 *and* Bioinformatics 2025 — distinct titles in bib) | Function-guided / multimodal GO knowledge | GO-encoder teacher ideas; check which title | F | Disambiguate before port |
| **GOBoost** (Bioinformatics 2025) | Long-tail GO | Rare-term loss / sampling | C | Compete with TransFew experts / ProtNote focal |
| **CAFA4 / CAFA5 reports** (bioRxiv 2026) | Evaluation truth | Protocol / ensemble lessons (GOCurator) | A | Foundational for claims |

### Also on bib / must track (2y window)

PoET-2, ProteinVista, ProMiSE, ProLong-Bench, OOD pLMs workshop, FAPM, DualGOFiller, ProtFun, MZSGO, “Advancing generative LLMs toward discriminative PFP”, retrieval-augmented PLMs — triage each to gap or **defer**.

---

## 4. Layer 3 — ~5 year window (still active methods)

DeepGO-SE, DeepGOZero, DeepGOPlus, InterLabelGO+, TransFew, TALE/TALE+, NetGO 2/3, SPROF-GO, PFresGO, ProteInfer, CLEAN, PhiGnet, DPFunc, GOBeacon, ProtST, ProTranslator, BioTranslator, C-HMCNN, GORetriever, Schmirler/Rost PEFT, Wenzel interpretability, ESM2/ESM3 era.

Use for: hybrid fusion math, hierarchy constraints, rare-term tricks, PEFT defaults—**after** Layer 0/2 comparison.

---

## 5. Layer 4 — foundational + pioneering authors (date-agnostic)

These constrain design even when “old.”

| Line / author | Work | Constraint on us |
|---|---|---|
| **Altschul et al.** | BLAST / PSI-BLAST | Homology transfer is the bar; details of weighting matter (Rost CAFA note) |
| **Radivojac / Friedberg / CAFA** | CAFA1–5; Fmax; IA (Clark & Radivojac) | Claim metric = cafaeval IA-Fmax; no cross-paper number shopping |
| **Ashburner / GO Consortium** | Gene Ontology | True-path; namespaces; evolving defs (STAR-GO motivation) |
| **Rost lab** | Homology bar high (2013); pLM finetune (Schmirler 2024); interpretability | Always beat homology-aware baseline; prefer PEFT |
| **Hoehndorf / Kulmanov** | DeepGO → DeepGOPlus → DeepGOZero → DeepGO-SE | Ontology-aware / entailment lineage |
| **Orengo / CATH FunFams / GOBeacon** | Family-based GO transfer | Domain/family evidence still competitive |
| **ZhuLab** | GOLabeler → GORetriever → GOCurator (CAFA5) | Text/literature arm is SOTA-proven |
| **Freddolino** | InterLabelGO+ | Dynamic homology↔DL weighting |
| **Lin / Meta ESM** | ESM2 evolutionary-scale LMs | Our backbone lineage |
| **Xu / Wang** | ProTranslator, BioTranslator, ProtST | Text↔protein translation paradigm |
| **Giunchiglia & Lukasiewicz** | C-HMCNN | Parent≥child coherence (we use MCM) |

Domain / CDD / ProDom-era GO-from-domains papers: support InterPro as feature, not InterPro2GO-alone (GUARDRAILS).

---

## 6. Fit-gate template (required before any new adopt)

For candidate *X* from any layer:

1. **Incumbent:** what Layer-0 piece does *X* touch?  
2. **Gap ID:** A–G  
3. **Component (≤3 sentences):** not “port the paper”  
4. **Competitors:** at least one shortlist + one venue-2y alternative  
5. **Kill test:** metric, split, vs mean-pool/TRIV/knn; Holm if claiming win  
6. **GUARDRAILS:** which failure mode it is *not* repeating  
7. **Decision:** adopt / defer / reject — with one-line reason  

---

## 7. Immediate implications (revises prior plan)

1. **Keep** Layer-0 knn + hard blend + HPSA + `label_text` scaffold.  
2. **Before** locking InterLabelGO+ dynamic weights: compare to **AltereGO score-level fusion** and STAR-GO label reps on the same gap D/F.  
3. **Before** locking ProtNote E5 as final label encoder: A/B kill-test against **STAR-GO hierarchical semantic GO embeddings** and TransFew BioBERT+GCN.  
4. **Schmirler LoRA** remains high priority (foundational PEFT result + InstructPLM-mu recipe caution)—still kill-test vs frozen.  
5. **GO-GPT hierarchical modeling** (not BioReason CoT) enters the candidate set for F/A.  
6. **Magneton / ectended** only after measure-first substructure signal.  
7. Parallel: knn IA/OBO parity (A) — measurement, not novelty.

---

## 8. Maintenance

- When bib.txt or a venue list grows, add rows under §3–5; do not silently promote to adopt.  
- `NAMED_ALGO_COMPONENT_ADOPTION.md` = candidate ledger; **this file** = ranking law.  
- Coverage audit (`08_bib_coverage_audit.md`) stays the checklist for “did we miss a named method?”
