# 08 — Bibliography Coverage Audit: `bib.txt` vs. literature docs 01–06

Scope: this file audits every distinct citation in `bib.txt` against
`01_finetuning_transfer_instruction.md`, `02_alignment.md`, `03_peft.md`,
`04_quant_pruning.md`, `05_architecture_novelty.md`, and
`06_sota_targets_and_interpro_revalidation.md`. "Referenced" means the paper
is named (by title, short-name, or author-year) in a doc's body text and/or
its References list — not merely topically adjacent. Every status below was
checked with a direct `grep -i` pass over the six docs for the paper's name
in addition to a manual re-read of all six files; grep hits that were false
positives (e.g. "CLEAN" matching the English word "cleanly") are called out.

`bib.txt` is a run-on, poorly line-broken file: titles, author/year strings,
and URLs are frequently interleaved so that a URL on one physical line
belongs to the title on the previous or next line. The table below is
organized by the `bib.txt` line number the citation's title text appears on
(1-indexed as returned by the Read tool), with a running ID, so any row can
be traced back to the source file. Two apparent duplicate pairs exist in
`bib.txt` itself (same paper cited twice under a short-name and a full
title, or twice under two different title phrasings) — these are marked
"dup of #N" rather than double-counted.

## Summary counts

- **Distinct citations in `bib.txt` (after dedup): 79**
- **Covered (named in at least one of docs 01–06): 29** (~37%)
- **Partially covered (dataset/topic discussed, but paper itself not cited by name/authors): 1** (C13)
- **Ambiguous parse, cannot confidently resolve: 1** (C26)
- **Off-topic / likely stray paste, not a protein-function-prediction paper: 2** (C2, C3)
- **Missing (not named anywhere in docs 01–06): 46** (~58%)

Of the user's explicit 34-item named-baseline checklist (DeepGOPlus … ProGen2),
**14 are covered and 20 are missing** — see the dedicated checklist table in
section 3.

## 1. Full line-by-line coverage table

| # | bib.txt line | Citation | Status | Covered in (doc, location) | Notes |
|---|---|---|---|---|---|
| C1 | 1 | ProtGPT2 | **MISSING** | — | Generative PLM; relevant to goal.md's de novo binder-generation mandate, which docs 01–06 do not yet address. |
| C2 | 1 | scvi-tools | **OFF-TOPIC** | — | Single-cell genomics toolkit, not a protein-function-prediction paper. Likely stray text in `bib.txt`. |
| C3 | 2 | totalVI | **OFF-TOPIC** | — | Single-cell multi-omics method (CITE-seq), not PFP-related. Likely stray text. |
| C4 | 3, 9 (dup title) | Prot2Text-V2 (NeurIPS 2025) / "Prot2Text-V2: Protein Function Prediction with Multimodal Contrastive Alignment" | **COVERED** | 01 §2, §3, References (Fei et al., 2025) | Core recommendation of doc01's `ForwardHead` design. |
| C5 | 3, 9 (dup title) | ProtGO (Bioinformatics 2025) / "ProtGO: universal protein function prediction utilizing multi-modal gene ontology knowledge" | **COVERED** | 01 §2, §3, References (Wang et al., 2025) | Cited as the modality-fusion blueprint. |
| C6 | 3 | PoET-2 (NeurIPS 2025) | **MISSING** | — | |
| C7 | 3 | ProteinVista (ICLR 2026 Submission) | **MISSING** | — | |
| C8 | 5 | ProLong-Bench (ICLR 2027 Submission) | **MISSING** | — | |
| C9 | 5 | ProMiSE (ICML 2026) | **MISSING** | — | |
| C10 | 5 | Out-of-Distribution Generalization of pLMs (ICML 2026 GenBio Workshop) | **MISSING** | — | grep hit on "Out-of-Distribution" in 02_alignment.md is unrelated text ("out-of-distribution responses" re: DPO), not this paper. |
| C11 | 6 | ProtT3 | **MISSING** | — | |
| C12 | 6 | "Generalist biological artificial intelligence in modeling the language of life" | **MISSING** | — | |
| C13 | 6 | "BioReason-Pro: Advancing Protein Function Prediction with Multimodal Biological Reasoning" | **PARTIAL** | 01 §4 (open questions), 06 §2 | The *dataset* (`wanglab/gogpt-training-data`, `bioreason-pro-test-data`) is discussed extensively re: homology leakage, but the BioReason-Pro paper/method itself is never cited by author or title. |
| C14 | 6 | "BIOREASON: Incentivizing Multimodal Biological Reasoning within a DNA-LLM Model" (arXiv:2505.23579) | **MISSING** | — | Distinct from C13; a DNA-LLM reasoning paper, not referenced anywhere. |
| C15 | 6, 18 (dup, see C79) | "Evolutionary-scale prediction of atomic level protein structure with a language model" (ESM2, Lin et al.) | **COVERED** | 03 References (Lin, Akin, Rao et al., 2022/2023) | ESM2 is the pipeline's backbone throughout; also implicitly assumed in 01/05/06. |
| C16 | 6 | EigenFold: Generative Protein Structure Prediction with Diffusion Models (arXiv:2304.02198) | **COVERED (weak)** | 05 References (Jing et al., 2023) | Listed in the References section only — not discussed anywhere in 05's body text. |
| C17 | 6 | "A systematic review of protein language models for protein structure prediction and a proposed biological readiness taxonomy" | **MISSING** | — | |
| C18 | 7 | "Advancing generative large language models toward discriminative performance in protein function prediction" | **MISSING** | — | |
| C19 | 8 | S2DA-GO: enhancing protein function prediction via gradient-decoupled cross-attention and semantic priors | **MISSING** | — | |
| C20 | 9 | STAR-GO: improving protein function prediction by learning to hierarchically integrate ontology-informed semantic embeddings | **MISSING** | — | |
| C21 | 9 | "Understanding protein function with a multimodal retrieval-augmented foundation model" | **MISSING** | — | |
| C22 | 9 | "Protein function-conditioned language models for variant effect prediction and controllable design" | **MISSING** | — | |
| C23 | 10 | "A unified multimodal model for generalizable zero-shot and supervised protein function prediction" | **MISSING** | — | Possibly the same underlying paper as C63 (MZSGO) cited under a second title elsewhere in `bib.txt` — see §4. |
| C24 | 10 | "GREATER THAN THE SUM OF ITS PARTS: BUILDING SUBSTRUCTURE INTO PROTEIN ENCODING MODELS" (Magneton) | **COVERED** | 05 §4, References (Zitnik lab, 2026, ICLR 2026 poster) | Discussed at length as a measure-first candidate for sub-domain motif signal. |
| C25 | 10–12 | DeepGO-SE, "Protein function prediction as approximate semantic entailment" (Kulmanov, Guzman-Vega, Duek Roggli, Lane, Arold, Hoehndorf, *Nat. Mach. Intell.* 6:220, 2024) | **COVERED** | 06 §1 (table, two rows with conflicting Fmax figures from different sources, discussed explicitly) | |
| C26 | 12 | "ProtBert Wenzel et al. (2024)" | **AMBIGUOUS** | — | Unclear whether this is (a) a mis-paste that really means "Wenzel et al. (2024)," which IS covered (01, 03, 05 all cite Wenzel, Grüner, Strodthoff 2024), or (b) a separate reference to ProtBert/ProtTrans (Elnaggar et al.), which is NOT covered anywhere. Treated as unresolved — see §4. |
| C27 | 12 | GOCurator (ZhuLab) | **COVERED** | 01 §2 (body text: "won CAFA5 as part of GOCurator (Yan et al., 2024)") | |
| C28 | 12 | GOLabeler (ZhuLab) (You et al., Bioinformatics 2018) | **MISSING** | — | |
| C29 | 12 | "On the state of protein function prediction: a report on the fourth CAFA challenge" (Ramola et al., bioRxiv 2026) | **MISSING** | — | CAFA3/CAFA5 are discussed as evaluation benchmarks (doc06), but this CAFA4 report paper itself is never cited. |
| C30 | 12 | "Advances in protein function prediction from the Fifth CAFA Challenge" (De Paolis Kaluza et al., bioRxiv 2026) | **MISSING** | — | Same gap as C29 — CAFA5 is mentioned as a benchmark/competition several times, but this report paper is not cited. |
| C31 | 12 | DeepGOZero (Kulmanov and Hoehndorf, Bioinformatics 2022) | **COVERED** | 06 §1 (named as DeepGO-SE's baseline comparator, "~7% over DeepGOZero/MLP baselines") | |
| C32 | 12 | DeepGOPlus (Kulmanov and Hoehndorf, Bioinformatics 2020) | **COVERED** | 06 §1 (table, extensively discussed) | |
| C33 | 12 | DeepGO / "DeepGoO" (Kulmanov, Khan, Hoehndorf, Bioinformatics 2018) | **MISSING** | — | The original 2018 DeepGO is distinct from DeepGOPlus/DeepGOZero (both covered) and is not itself named. |
| C34 | 12 | **PFresGO** (Pan et al., Bioinformatics 2023) | **MISSING** | — | User-flagged baseline. Confirmed absent by direct grep and full read. |
| C35 | 12 | **TransFew** (Boadu and Cheng, Bioinformatics Advances 2024) | **COVERED** | 06 §1 (table, discussed) | |
| C36 | 12 | **TALE / TALE+** (Cao and Shen, Bioinformatics 2021) | **COVERED** | 06 §1 (table, named; "no Fmax table was located") | |
| C37 | 12 | **InterLabelGO+** (Liu, Zhang, Freddolino, Bioinformatics 2024) | **COVERED** | 06 §1 (table, discussed) | |
| C38 | 12 | ProtBoost (Chervov et al., arXiv:2412.04529, 2024) | **MISSING** | — | |
| C39 | 12 | **C-HMCNN** ("Coherent Hierarchical Multi-Label Classification Networks," Giunchiglia and Lukasiewicz, NeurIPS 2020) | **MISSING** | — | User-flagged. Doc01 recommends "hierarchy-constrained decoding (max-constraint/HC-ELO)" without citing or comparing to C-HMCNN, the standard hierarchy-coherence baseline — a real gap given the project's own design choice. |
| C40 | 12 | **PANDA2** | **MISSING** | — | User-flagged. |
| C41 | 12 | **GOProFormer** | **MISSING** | — | User-flagged. |
| C42 | 12 | **HEAL** | **MISSING** | — | User-flagged. |
| C43 | 12 | **GAT-GO** | **MISSING** | — | User-flagged. Directly relevant to doc05's structure-channel discussion (contact maps, SaProt, DPFunc) but not itself cited. |
| C44 | 12 | **Struct2GO** | **MISSING** | — | User-flagged. |
| C45 | 12 | **ATGO / ATGO+** | **MISSING** | — | User-flagged. |
| C46 | 12 | **NetGO3.0** (Wang et al., *Genomics, Proteomics & Bioinformatics* 21:349, 2023) | **COVERED** | 06 §1 (table, extensively discussed) | |
| C47 | 12 | NetGO 2.0 (NAR 2021) | **COVERED (brief)** | 06 §1 (named only, inside NetGO3.0's description: "replacing NetGO2.0's Seq-RNN component") | Named but not independently discussed. |
| C48 | 12 | **DPFunc** (Wang et al., *Nat. Commun.* 16:70, 2025) | **COVERED** | 05 §2, 06 §1 (table) | |
| C49 | 12 | **PhiGnet** (Jang et al., *Nat. Commun.* 15:6601, 2024) | **COVERED** | 05 §2, 06 §4, References | |
| C50 | 12 | **GOBeacon** (Lin, Miller, Gu, Orengo, Protein Science 2025) | **COVERED** | 06 §1 (table, named; "no Fmax table was located") | |
| C51 | 12 | **SaProt** (Su et al., ICLR 2024) | **COVERED** | 05 §2, References | |
| C52 | 12 | **FAPM** (Bioinformatics 2024) | **MISSING** | — | User-flagged. Would fit doc01's multimodal-fusion theme. |
| C53 | 12 | Wenzel, Grüner, Strodthoff, "Insights Into the Inner Workings of Transformer Models for Protein Function Prediction" (Bioinformatics btae031, 2024 / arXiv:2309.03631) | **COVERED** | 01 §2, 03 §2, 05 §1 & §4, References | Heavily cited across three docs. |
| C54 | 12 | Schmirler, Heinzinger, Rost, "Fine-tuning protein language models boosts predictions across diverse tasks" (*Nat. Commun.* 15:7407, 2024) | **COVERED** | 01 §1 & §3, 03 §1, 05 §1, References | Load-bearing citation for the PEFT-vs-full-finetune decision. |
| C55 | 12 | **ProteInfer** (Sanderson et al., eLife 2023) | **COVERED (brief)** | 06 §1 (named as ProtNote's supervised-setting comparator) | |
| C56 | 12 | **CLEAN** (Yu et al., Science 2023) | **MISSING** | — | User-flagged. Grep hits for "clean" in 04 and 06 are false positives (the English word "cleanly" / "a clean negative result"), confirmed by direct inspection — the method CLEAN is not cited anywhere. |
| C57 | 12 | ProtNLM (Google) | **MISSING** | — | |
| C58 | 12 | **ProtNote** (Char et al., Bioinformatics 2025) | **COVERED** | 06 §1 (table, discussed) | |
| C59 | 12 | **ProTranslator** (Xu and Wang, RECOMB 2022 / arXiv:2204.10286) | **COVERED** | 01 §2, References | |
| C60 | 12 | **BioTranslator** (Nature Communications 2023) | **COVERED** | 01 §2, References | |
| C61 | 12 | **ProtST** (Xu et al., ICML 2023 / arXiv:2301.12040) | **COVERED** | 01 §2, References | |
| C62 | 12 | GoORetriever / GORetriever (Yan et al., Bioinformatics 40(Suppl 2):ii53, 2024) | **COVERED** | 01 §2, References | Bib.txt's "GoORetriever" and doc01's "GORetriever" are the same Yan et al. paper (confirmed via GitHub repo match: ZhuLab-Fudan/GORetriever). |
| C63 | 12 | MZSGO, unified multimodal zero-shot model (Bioinformatics 2026) | **MISSING** | — | Possibly a dup of C23 under a different title — see §4. |
| C64 | 12 | HiFun | **MISSING** | — | |
| C65 | 12 | GOAnnotator | **COVERED** | 01 §2, References (Yan et al., 2025) | |
| C66 | 12 | ProtCLIP | **MISSING** | — | |
| C67 | 12 | "Balancing Gene Ontology annotation specificity in protein function prediction based on the protein sequence large graph" | **MISSING** | — | |
| C68 | 13 | **GOBoost**: leveraging long-tail gene ontology terms for accurate protein function prediction | **MISSING** | — | User-flagged. Directly on-topic for this project's repeated long-tail/rare-term concern (doc02's RAFT reward-hacking discussion, doc01's imbalance handling) yet not cited. |
| C69 | 13 | "Protein function prediction using GO similarity-based heterogeneous network propagation" | **MISSING** | — | |
| C70 | 14 | **ProGen2**: Exploring the boundaries of protein language models | **MISSING** | — | User-flagged. Relevant to goal.md's de novo generation mandate. |
| C71 | 15 | "Fast and accurate protein function prediction from sequence through pretrained language model and homology-based label diffusion" | **COVERED** | 06 §1 (table — matched to SPROF-GO, Yuan et al.) | Title match confirmed via the shared phrase "homology-based label diffusion," which doc06 uses verbatim to describe SPROF-GO's method. Venue discrepancy flagged in §4: `bib.txt` implies *Cell Systems*, doc06 cites *Briefings in Bioinformatics* 24(3), 2023. |
| C72 | 16 | "Token-Wise Residual Latent Adapters: Steering Seq2Seq Models for Protein Fitness Extrapolation" | **MISSING** | — | |
| C73 | 16 | "Retrieval Augmented Protein Language Models for Protein Structure Prediction" (RAGFold) | **COVERED (weak)** | 05 References (Lee et al., bioRxiv 10.1101/2024.12.02.626519) | Listed in References only, not discussed in 05's body text. |
| C74 | 16 | "Prediction of human protein function according to Gene Ontology categories" | **MISSING** | — | |
| C75 | 16 | "Predicting Gene Ontology Functions from ProDom and CDD Protein Domains" | **MISSING** | — | |
| C76 | 17 | "Improving automatic GO annotation with semantic similarity" | **MISSING** | — | |
| C77 | 17 | "ProtFun: a protein function prediction model using graph attention networks with a protein large language model" | **MISSING** | — | |
| C78 | 17 | **DualGOFiller**: A Dual-Channel Graph Neural Network with Contrastive Learning for Enhancing Function Prediction in Partially Annotated Proteins | **MISSING** | — | User-flagged. |
| C79 | 18 | "Language models of protein sequences at the scale of evolution enable accurate structure prediction" | **dup of C15** | ESM2 (Lin et al.) | Same underlying ESM2 paper cited under a second title phrasing. |
| C80 | 18 | "Evaluating the advancements in protein language models for encoding strategies in protein function prediction: a comprehensive review" | **MISSING** | — | |

Non-paper resource links in `bib.txt` line 17 (GO ontology documentation page,
NCBI CDD database page) are reference/data resources, not citable papers, and
are excluded from the count above.

## 2. Special-attention SOTA / CAFA-benchmark baseline checklist

Every name on the explicit checklist, cross-referenced against the table above:

| Baseline | Status | Doc |
|---|---|---|
| DeepGOPlus | COVERED | 06 |
| DeepGO-SE | COVERED | 06 |
| SPROF-GO | COVERED | 06 |
| InterLabelGO+ | COVERED | 06 |
| DPFunc | COVERED | 05, 06 |
| NetGO3.0 | COVERED | 06 |
| TransFew | COVERED | 06 |
| TALE/TALE+ | COVERED | 06 |
| PFresGO | **MISSING** | — |
| ProtNote | COVERED | 06 |
| ProTranslator | COVERED | 01 |
| BioTranslator | COVERED | 01 |
| ProtST | COVERED | 01 |
| CLEAN | **MISSING** | — |
| ProteInfer | COVERED | 06 |
| GOBeacon | COVERED | 06 |
| SaProt | COVERED | 05 |
| FAPM | **MISSING** | — |
| C-HMCNN | **MISSING** | — |
| PANDA2 | **MISSING** | — |
| GOProFormer | **MISSING** | — |
| HEAL | **MISSING** | — |
| GAT-GO | **MISSING** | — |
| Struct2GO | **MISSING** | — |
| ATGO/ATGO+ | **MISSING** | — |
| GOBoost | **MISSING** | — |
| DualGOFiller | **MISSING** | — |
| ProtGO | COVERED | 01 |
| Prot2Text-V2 | COVERED | 01 |
| ProtGPT2 | **MISSING** | — |
| ProGen2 | **MISSING** | — |

**14 of 31 covered, 17 missing** (two entries, PANDA2/GOProFormer/HEAL/GAT-GO/Struct2GO/ATGO+, count as six separate baselines inside one checklist bullet, all missing).

## 3. Citations I could not confidently match

- **C26** ("ProtBert Wenzel et al. (2024)") — cannot determine whether `bib.txt` means the Wenzel et al. 2024 interpretability paper (covered in 01/03/05) or a separate ProtBert/ProtTrans citation (not covered anywhere). Recommend the user clarify or re-paste this `bib.txt` line with cleaner separation.
- **C23 / C63** ("A unified multimodal model for generalizable zero-shot and supervised protein function prediction" vs. "MZSGO ... unified multimodal zero-shot model") — these read as the same paper cited twice under two different title phrasings 2 lines apart in `bib.txt`; treated as two rows above out of caution, but likely one gap, not two.
- **C71** (SPROF-GO) — title/method match to doc06's SPROF-GO citation is strong (shared "homology-based label diffusion" phrase), but the venue in `bib.txt` (cell.com, i.e. *Cell Systems*) does not match doc06's cited venue (*Briefings in Bioinformatics* 24(3), 2023). Likely a bib.txt URL/venue mix-up rather than a different paper, but not independently verified against the actual DOI.
- **C2 / C3** (scvi-tools, totalVI) — almost certainly stray text unrelated to protein function prediction (single-cell genomics tools), not genuine bibliography entries for this project; flagged rather than silently dropped.

## 4. Top 10 uncovered citations most worth adding to the next literature pass

1. **CLEAN** (Yu et al., Science 2023) — flagship contrastive-learning EC/function-prediction baseline; its absence from doc06 ("SOTA numeric targets") is the single most conspicuous gap given how often CLEAN is cited as a comparator in the field.
2. **PFresGO** (Pan et al., Bioinformatics 2023) — explicitly named by the user as a baseline that must be addressed; currently absent from any SOTA comparison.
3. **C-HMCNN** (Giunchiglia & Lukasiewicz, NeurIPS 2020) — doc01 commits to "hierarchy-constrained decoding (max-constraint/HC-ELO)" as a design choice but never grounds it against C-HMCNN, the standard hierarchy-coherence baseline it is implicitly competing with.
4. **GAT-GO / Struct2GO / HEAL / PANDA2 / GOProFormer / ATGO+** (structure-aware GNN family) — this is precisely the method family doc05 needs to cite when it says "two structure experiments already failed" and recommends "measure before building again"; without reading what these did differently, that recommendation can't be fully grounded.
5. **ProGen2** — directly relevant to goal.md's de novo functional-binder-generation mandate, which none of docs 01–06 currently address (they are entirely GO-classification-focused).
6. **ProtGPT2** — same gap as ProGen2: the generative/design half of goal.md's dual mandate is currently literature-ungrounded.
7. **GOBoost** (long-tail GO terms) — the project's own evaluation plan (doc02, doc06) repeatedly centers on long-tail/rare-term performance; a method built specifically for that problem is missing from the review.
8. **DualGOFiller** (partially-annotated proteins, contrastive GNN) — relevant to incomplete/noisy annotation handling, an open problem goal.md raises ("clean, curated and harmonised" data) that no current doc addresses from the modeling side.
9. **FAPM** (Bioinformatics 2024) — falls squarely into doc01's multimodal-fusion theme (alongside ProtGO, Prot2Text-V2) but is entirely unexamined.
10. **CAFA4 and CAFA5 challenge report papers** (Ramola et al.; De Paolis Kaluza et al., both bioRxiv 2026) — these are the authoritative primary sources defining the CAFA evaluation protocol that doc06 relies on extensively ("CAFA-style Fmax is not one number"); citing the actual report papers rather than only the competition name would strengthen that section's grounding.
