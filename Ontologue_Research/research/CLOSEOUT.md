# Research closeout and claim boundary

Master source inspected at 9801c5b679c4000febfaf1d972a2ba45af35727a. The original goal.md, bib.txt, ectended_Data_Table.txt and historical work must remain unchanged. This package replaces the active root entrypoint, not the research archive. `evidence/` contains compact copies of actual uploaded summaries; it is never imported by training or inference. Original historical registry lives in history.tsv and RESEARCH.md. All other scores must retain their own benchmark/ontology/cutoff.

## What survives

- Exact validated competitive stage source (SHA256 fcf5acbb3f225919751ef68fbd8ebe2cef3fec7ae90ee5bcfc4e32ae5781c2c6), frozen ESM2-650M final-layer residue-weighted mean, published PU-GO DGPRO architecture with BCE. Original model was selected on all development validation, so later within-validation screening is exploratory, not independent confirmation.
- HiGO-R2 sharp KNN voting formula from the Unified implementation: 50 distinct references, bitscore times exp((identity - best_identity)/5) where identity is percent, aspect-normalized. This is the sharp transfer component, NOT the entire historical HiGO-R2 stacker, which stays a separate native comparator.
- Raw ESM2 cosine KNN, no supervised projection; temperature .05, K=50, training-only labels, aspect normalization. Its earlier evidence was from a different encoder and cohort, so it must be re-evaluated here.
- Fixed max, mean and no-hit fallback controls; bounded rare-supported max policy is an experimental heuristic, not established novelty. It never decreases neural scores, but top-K truncation and threshold selection mean it cannot guarantee preserved predictions or precision.
- Hierarchy max propagation, full common ontology metrics, fixed thresholds and explicit external overlap/provenance. No target labels used for policy selection.

## What is rejected or deferred

- Distorted sampled BCE and small retrieval reference DB; failed learned routing, projection, local-attention and generic site loss. No repeat of these runs unchanged.
- Native F1-650M forecasting and native HiGO-R2/TraceGO, GOAlpha, SPROF-GO and BioReason-Pro 2 still require matched external execution; prior historical scores are not substitute predictions. GOAlpha cannot run under current account: Docker permission denied, partial extraction excluded utils, no Apptainer/Singularity/Podman in latest survey. No privilege workaround and no fake GOAlpha result.
- Structural contacts/distances, conservation, independent M-CSA/BioLiP2 harmonization remain absent. Curated UniProt site coverage is train-only; failed auxiliary experiment does not refute functional relevance. No validated residue attribution, full text-to-text/reverse binder capability, or completed all-method literature/PEFT review. Preserve those original research requirements, not silently mark complete.

## Latest real evidence

95,956 training / 12,191 validation / 11,996 audit. Development DGPRO-BCE mean IA-Fmax .513261 vs sharp .440847; fixed audit .5013 vs .4456, paired difference +.0557, 95% cluster-bootstrap CI [.0441,.0665]. Macro AUPR .1331 vs .1656; exact-set accuracy .0764 vs .1175. External 6,112 BioReason2 tier1 benchmark with historical IA: neural .467667 vs GO-GPT ep75 binary .552 mean IA-Fmax. This gap is descriptive; temporal fairness not established. Published BioReason2 evaluation defaults to tier1 union tier2 and CAFA6 IA. The new benchmark builder enforces union and scored aspects, but evaluator uses locked historical IA, explicitly recorded. Published absolute scores are not directly comparable until same evaluator resources are verified.

## Why competitive data matters

GO-GPT v2's dataset card describes training on `proteins/train` (133,114 rows) plus `proteins_extra/train` (102,851 rows), tier1∪tier2, frozen layer-27 ESM2-650M. Our old 2023 snapshot and low-homology split are not matched training information. The strongest next scientific experiment if the canonical historical predictor remains below GO-GPT is a separately registered contemporary training track with the same pinned public train splits, independent annotation provenance, accession+sequence exclusions, grouped validation and a new untouched temporal cohort. Do not reuse public test feedback for tuning. The present package does not implement that new data acquisition/training track; it can refit on a separately prepared compatible dataset, but current inference intentionally requires the actual BCE-17 selection lock.

## Sources

- Original source: https://github.com/Abhignya-Jagathpally/Ontologue/tree/9801c5b679c4000febfaf1d972a2ba45af35727a
- Historical PFA: https://github.com/Abhignya-Jagathpally/PFA/tree/402e7632f6627ae4a96eac759f3fde8484071f80
- PU-GO (Zhapa-Camacho et al., Bioinformatics 2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11211813/ ; native repo https://github.com/bio-ontology-research-group/PU-GO/tree/7e6bce9c27ccf48e5f6860af4a815525032f7d82
- CAFA6 winning solution: https://www.kaggle.com/competitions/cafa-6-protein-function-prediction/writeups/1st-place-solution-for-the-cafa-6-protein-function
- Dataset: https://huggingface.co/datasets/wanglab/bioreason-pro-v2/tree/26c5b0c34a8a416b13f10dc8e2801192d2b9c941
- BioReason-Pro 2 evaluator: https://github.com/NVIDIA-BioNeMo/BioReason-Pro-2/blob/ad8ac14febe1e964a4e494f36e096a46aa3b0b2c/evals/cafa/cafa_evals.py
- Fine-tuning review: https://arxiv.org/html/2408.13296v1

No SOTA, novelty, agent dispatch or real-GPU execution claim is made by this consolidation.
