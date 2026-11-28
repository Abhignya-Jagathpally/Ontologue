# Named algorithm components → current gaps (text-to-text + finetuning focus)

**Date:** 2026-11-26 (revised same day)  
**Trigger:** Live metric path had almost no *named* PFP algorithms—only HiGO-R2 knn + in-house HPSA. That is reinventing around a circle we already own. This note extracts **components** from prior proposed / bib algorithms (narrowed to text↔protein and finetuning), mapped to **actual** shortcomings.

**Ranking law:** See `LITERATURE_PRIORITY_FRAMEWORK.md`. User shortlist is **fit-gated** (adopt only if best for the gap). Also require venue ~2y / ~5y sweep + foundational/pioneer constraints—do not treat this ledger as exclusive.

**Keep:** `knn_sharp` T5_k50_g0_na + cafaeval IA-Fmax + hard identity-bin blend + mean-pool/TRIV gates.  
**Change:** Stop treating HPSA random `term_emb` + frozen-only ESM as the whole story; **candidate** named components below (STAR-GO / AltereGO / GO-GPT hierarchy / GOBoost / ProtCLIP / HOPER compete with ProtNote/InterLabelGO+ where noted).

---

## 1. Current shortcomings (what to fix)

| ID | Failure | Evidence |
|---|---|---|
| A | knn IA-Fw gap vs PFA HiGO-R2 | test 0.6974 vs 0.7206 (−0.023); IA/OBO/vocab |
| B | Swiss-Prot train → TrEMBL/A0A test shift | train ~5.5% A0A; test ~61% A0A |
| C | Long-tail / rare GO | TRIV still competitive; vocab ≫ balanced terms |
| D | Neural does not close gap over homology | HPSA not yet headline vs knn; mid bins underused |
| E | Reverse GO→sequence not on metric path | goal.md / ProtST–ProTranslator mandate dropped |
| F | Hierarchy only via MCM post-hoc | no text/label semantic transfer across related terms |
| G | Text-to-text / instruction path retired without redesign | Wave-5 ForwardHead Flan-T5 unscored properly |

---

## 2. Named algorithms → useful **components** (not full rewrites)

### Text-to-text / multimodal text (priority set)

| Algorithm | One-line method | Component to take | Addresses | Do **not** port |
|---|---|---|---|---|
| **ProtNote** (Char et al., Bioinformatics 2025; microsoft/protnote) | Protein encoder × free-text GO description encoder (E5); score via multimodal matching; focal loss + short/long def augmentation; zero-shot new GO | (1) **Cached GO-definition text embeddings as term queries** instead of `nn.Parameter` random `term_emb`; (2) focal / rare-aware loss; (3) short↔long definition augmentation | C, D, F, B (text transfer when homology weak) | Full ProteInfer CNN stack; replacing knn |
| **Prot2Text-V2** (Fei et al., NeurIPS 2025) | ESM2-3B → nonlinear projector → LLaMA; **H-SCALE** contrastive align then **LoRA instruction SFT** for function captions | (1) **Two-stage: contrastive align protein↔text before SFT**; (2) small projector + LoRA on decoder; (3) manual instruction templates (“list GO / describe function”) | D, E, G; B if captions include TrEMBL-style sparse text | 8B LLaMA as metric requirement; lexical-only eval as SOTA claim |
| **ProTranslator** (Xu & Wang, RECOMB 2022) | GO **textual description → protein** as translation / retrieval | **ReverseRetriever**: embed GO defs, retrieve sequences (nearest neighbor in shared space) | E, C (sparse/novel terms) | Generative AA decoder as primary scorer |
| **BioTranslator** (Xu et al., Nat Commun 2023) | Fine-tune PubMedBERT on many ontology texts; map free text → protein space; beats DeepGOPlus on few-shot GO | **Ontology-text-finetuned label encoder** (not random IDs) | C, E, F | Replacing sequence model with text-only |
| **ProtST** (Xu et al., ICML 2023) | Unimodal mask + multimodal align + multimodal mask on ProtDescribe | **Multimodal alignment objective** on sequence↔SwissProt/GO text before GO head | D, E, B | Full re-pretrain from scratch if a ProtST checkpoint can be loaded |
| **GORetriever / GOCurator** (Yan et al.; CAFA5 #1 component) | Retrieve GO from similar protein descriptions; **rerank** GO defs vs literature/protein text | (1) Description-similarity candidate GO set; (2) cross-encoder rerank GO-def ↔ protein text | B (TrEMBL: use GOAnnotator auto-lit path), D, G | Assuming Swiss-Prot curated lit for all test (fails A0A) |
| **GOAnnotator** (Yan et al., 2025) | PubRetriever + GORetriever+; trains on Swiss-Prot **and TrEMBL** lit mix | **TrEMBL-aware literature retrieval** for A0A-heavy test | **B (primary)** | Expert-only Swiss-Prot lit pipeline |
| **ProtGO** (Wang et al., 2025) | Fuse PLM + GO-graph + taxonomy + text-alignment | Keep **modality fusion order** (text-align + taxonomy already partially in HPSA) | D, F | New MoE gate over modalities |

### Finetuning / hybrid (priority set)

| Algorithm | Finetune recipe | Component to take | Addresses | Conflicts / skip |
|---|---|---|---|---|
| **Schmirler et al. 2024** (Nat Commun) | LoRA on ESM2/ProtT5/Ankh; q/k/v/out; PEFT ≈ full FT, up to 4.5× faster | Put **LoRA(q,v,r=8)** back on **metric path** for 35M→150M (frozen-only is underpowered vs literature) | D | DoRA / fat LoRA all-layers (GUARDRAILS) |
| **InterLabelGO+** (Liu et al., Bioinformatics 2024) | ESM2 **last-3 layers** → MLPs; hierarchy post-process; **dynamic** DIAMOND weight \(w=\alpha+(1-\alpha)e^{-k\cdot\bar{ID}}\) | (1) Multi-layer ESM features; (2) **replace ad-hoc λ with InterLabelGO+ dynamic ID weight** (or soft blend schedule), keep hard bins as fallback ablation | D, A (fusion math), mid-ID bins | Learned stacker/MoE (banned) |
| **TransFew** (Boadu & Cheng 2024) | ESM2-t48 mean; **frequency-grouped MLP experts**; GO labels = BioBERT(def) + GCN(hierarchy); cross-attn fusion | (1) **GO definition + hierarchy label encoder**; (2) frequency-grouped heads for rare terms | **C (primary)**, F | t48-only capacity chase without PEFT budget |
| **SPROF-GO** (Yuan et al.) | PLM + self-attn pool + **homology label diffusion** | Optional diffusion **refine** of knn_sharp prior (not replace) | A, D | New diffusion as sole prior |
| **TALE / TALE+** | Transformer over seq + ontology-aware decoding | Hierarchy-aware decode already near MCM; keep MCM; add **label text** from TransFew/ProtNote | F | Full TALE reimplementation |
| **DeepGOPlus** | CNN + DiamondScore blend | Precedent for homology↔neural blend—already have hard blend; take **DiamondScore spirit** via InterLabelGO+ weights | D | CNN motif tower |
| **Ultimate Guide** (arXiv:2408.13296) | SFT → PEFT → instruction → alignment stages | Order: (1) fix label text + LoRA SFT on GO IDs/names, (2) Prot2Text-style instruction case, (3) RAFT only after SFT works | G | RLHF/RLAIF now |

---

## 3. Candidate adoptions (fit-gated — see LITERATURE_PRIORITY_FRAMEWORK §6)

Order = “look next,” not “must ship.” Competitors in italics must be compared before locking.

| Rank | Named source | Concrete change | Gap | Must beat / compare | Status |
|---|---|---|---|---|---|
| **1** | ProtNote + TransFew + BioTranslator | GO name+def → HPSA `term_emb` | C, F | *STAR-GO* hierarchical GO reps; TransFew BioBERT+GCN; ProtCLIP | **scaffold in** (`label_text`); E5/STAR-GO bake-off pending |
| **2** | InterLabelGO+ *or* AltereGO | Dynamic ID weight **or** score-level multi-PLM fusion; keep hard-bin ablation | D | each other + current λ(softplus) | **not locked** |
| **3** | Schmirler (+ InstructPLM-mu recipes) | LoRA(q,v,r=8) on metric path | D | frozen HPSA; no DoRA | pending |
| **4** | STAR-GO / S2DA-GO / GO-GPT hierarchy | Ontology-semantic / hierarchical GO modeling (not CoT reasoner) | F, C | ProtNote-only text init | pending look |
| **5** | Prot2Text-V2 / STELLA | Instruction align→SFT case; GO recovery via emb NN | G, E | mean-pool on same split | pending |
| **6** | GOAnnotator / GORetriever | Text/lit arm for A0A/TrEMBL | B | Swiss-Prot-only lit assumption | pending |
| **7** | GOBoost / HOPER | Long-tail / low-data | C | TransFew frequency experts | pending |
| **8** | ProTranslator / ProtST | ReverseRetriever | E, C | — | pending |

**Parity work that is *not* a new algorithm (still required):** close knn −0.023 via PFA IA/OBO/vocab (`KNN_GAP_DIAGNOSIS.md`)—that is measurement fidelity, not novelty.

---

## 4. Explicit non-goals (reinvention / GUARDRAILS)

- New learned MoE / stacker over DIAMOND+neural  
- Dense local-evidence router, STLE residual ensembles as headline  
- DoRA / high-rank all-layer LoRA  
- Structure GNN / ProstT5 / contact-as-feature as Phase I headline  
- BioReason CoT / SFT-RL as metric product  
- Replacing `knn_sharp` with a from-scratch homology module  

---

## 5. Implementation order (next engineering)

1. **Label-text term queries** (ProtNote/TransFew) — surgical change to `HPSA.term_emb` init + optional freeze.  
2. **InterLabelGO+ dynamic weight** beside hard blend — `blend.py` / evaluate fusion.  
3. **Schmirler LoRA on metric path** — `encoder.peft` default for `full` scenario.  
4. **Prot2Text-V2-style instruction case** with GO-ID recovery via def embeddings.  
5. **GOAnnotator-style text arm** for TrEMBL/A0A stratum report.  
6. Keep knn IA/OBO parity track in parallel (not blocked by 1–5).

---

## 6. References (named)

- ProtNote — Char et al., Bioinformatics 2025; https://github.com/microsoft/protnote  
- Prot2Text-V2 — Fei et al., NeurIPS 2025; arXiv:2505.11194; https://github.com/ColinFX/Prot2Text-V2  
- ProTranslator — Xu & Wang, arXiv:2204.10286  
- BioTranslator — Xu et al., Nat Commun 2023  
- ProtST — Xu et al., ICML 2023  
- GORetriever — Yan et al., Bioinformatics 2024 (CAFA5 GOCurator)  
- GOAnnotator — Yan et al., Bioinformatics 2025 (TrEMBL-aware lit)  
- InterLabelGO+ — Liu et al., Bioinformatics 2024; https://github.com/QuanEvans/InterLabelGO  
- TransFew — Boadu & Cheng, Bioinformatics Advances 2024  
- Schmirler, Heinzinger, Rost — Nat Commun 15:7407, 2024  
- SPROF-GO — Yuan et al.; TALE/TALE+ — Cao & Shen; ProtGO — Wang et al. 2025  
- Ultimate Guide to Fine-Tuning LLMs — arXiv:2408.13296  
