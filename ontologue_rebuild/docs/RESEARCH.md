# Research reconstruction and decision ledger

## Scope

Source review of public Ontologue, PFA and ProteinGO documentation (2026-11-28), not a clone or full source audit. Git network unavailable in the build environment. No independent agents or HPC execution were available. The repository is a clean alternative implementation; no upstream code was copied and no upstream files were changed. The full-scale source files and historical 30-hour logs were not reproduced. No SOTA claim.

## Observations and design

PFA's HiGO-R2: identity-sharpened DIAMOND label transfer uses bitscore times exp((identity percentage - maximum identity percentage)/5), top 50, aspect-specific denominator and GO max propagation. PFA also used frozen ESM2 entmax term queries, ancestor-mean query and C-HMCNN constraint loss, plus a learned per-term stacker. Reported overall retrieval 0.7206 vs full 0.7178 vs learned head 0.4815; TraceGO 0.7129 vs vote 0.7173. Remote strata favor SPROF-GO or GO-GPT in several bins. Preserve the transferable rule rather than the unhelpful stacker. The DIAMOND reimplementation uses one best HSP per reference; verify exact numerical parity against native PFA predictions before claiming reproduction.

Hypothesis: a separately trained sequence branch can improve poorly supported queries while leaving scores for well-covered close homologs unchanged. This is a conservative baseline hypothesis, not established novelty. A 4-value aspect-level mixing policy is selected on a grouped development policy split; a separate grouped confirmation split can veto it at policy-selected thresholds. Confirmation is part of development, not a test. No protein-wise confidence learning, no test-based routing. Identity and bidirectional HSP coverage are imperfect proxies for evolutionary evidence; validate the rule under multi-domain proteins and fragmented alignments. The policy calls all non-protected queries 'remote' internally; this includes high-identity low-coverage hits and should be stratified further for publication.

GO DAG: only is_a and part_of, same namespace, alternative IDs normalized, roots excluded from internal metrics, obsolete terms not automatically remapped. Postprocessing uses child-to-parent max; scores are not calibrated probabilities. Training is weighted softplus BCE with downweighted unknown labels, not a formal unbiased PU estimator. No arbitrary RL reward, GAT, contact feature, residual routing network, quantization or PCA is in the main path. Frozen encoder mean-pool caches are in-memory; windowed sequences are not silently truncated, but window boundaries lose long-range context. Optional attention is global pooling, not term-specific mechanistic interpretation; use score perturbation and independent site labels for validation. LoRA q/v rank 8 is an optional control. The instruction comparator uses a frozen ESM mean-pool prefix and FLAN-T5 teacher-forcing; generation is a separate developmental experiment, not the live scoring path. It is not a reproduction of Prot2Text-V2 or GO-GPT.

## Primary protocol and gates

1. Reproduce PFA retrieval on the original reference and compare every prediction/identity bin. Check clean cohorts and GO release, IA, evidence, qualifier and label delta alignment. Distinguish full and partial knowledge. Resolve Ontologue's implausible identity-bin distribution using raw DIAMOND/MMseqs TSVs, inspect percent versus fraction and coverage, reference cardinality and query ID mapping; the precise historical cause beyond reference-size effects is not established.
2. Train simple frozen ESM MLP and identity-sharpened transfer. Compare top-3, frequency, native HiGO-R2, GO-GPT greedy and sampled scores, SPROF-GO, InterLabelGO+, DeepGOPlus, PU-GO, TALE, DeepGO-SE, DPFunc (matched evidence), ProtNote and BioReason-Pro/Pro 2 on identical references and releases. External predictions must be obtained, normalized and scored with the same evaluator. Published metrics on different datasets are context only.
3. Test the guarded mixture vs retrieval alone on policy and confirmation. Also compare fixed blending and learned-only; if no positive transfer, stop and diagnose rare terms, missing positives, calibration, length, identity/coverage, species and annotation depth. Do not look at external test. Extend only if hypotheses survive.
4. Test at least three seeds, family-cluster paired bootstrap CIs, Holm correction and a preregistered primary metric. Compare IA Fmax, macro/micro AUPR, Smin, fixed-threshold F1, MCC, rare term recall, and coverage; exact-set/micro accuracy are supplementary. Require meaningful improvement over the best matched baseline, no unacceptable loss on close-homologue strata, and independent external replication. Current code does not implement confidence intervals, multi-seed aggregation or formal noninferiority tests; those are gates for publication, not results.
5. The historical temporal benchmark has been seen repeatedly in PFA and must be considered descriptive for this redesign. Register a fresh temporal cohort before further architecture selection. CAFA6 leaderboard scores are not directly comparable with historical CAFA5 IA or BioReason-Pro results.

## Literature map (verified source links, not a complete systematic review)

- PFA: https://github.com/Abhignya-Jagathpally/PFA ; Ontologue: https://github.com/Abhignya-Jagathpally/Ontologue ; TraceGO: https://github.com/Abhignya-Jagathpally/ProteinGO
- Prot2Text-V2 (NeurIPS 2025): https://github.com/ColinFX/Prot2Text-V2 — modular encoder/adapter/decoder, not GO-specific superiority.
- Fine-tuning review: https://arxiv.org/html/2408.13296v1 — seven-stage process; not a mandate to turn on every method.
- GO relations: https://geneontology.github.io/docs/ontology-relations/ — safe propagation semantics.
- PU-GO: https://pmc.ncbi.nlm.nih.gov/articles/PMC11211813/ — missing labels/PU motivation, not an implemented reproduction.
- SPROF-GO: https://pubmed.ncbi.nlm.nih.gov/36964722/ — remote benchmark, pretrained sequence and label diffusion.
- DPFunc: https://doi.org/10.1038/s41467-024-54816-8 — domain-guided structure evidence, not a reason to repeat failed contact features unconditionally.
- ProtNote: https://github.com/microsoft/protnote — semantic zero-shot candidate, not implemented.
- Semantic entailment: https://www.nature.com/articles/s42256-024-00795-w — ontology-aware comparator.
- S2DA-GO: https://pubmed.ncbi.nlm.nih.gov/42488347/ — recent semantic prior and gradient-decoupling design; investigate only after controlled baselines.
- OPUS-PLLM: https://doi.org/10.1186/s13059-026-04109-8 — generative vs discriminative evaluation; no comparable metric imported.
- LoRA: https://github.com/microsoft/LoRA — optional PEFT via HF implementation, not claimed as novelty.
- BioReason-Pro: https://www.biorxiv.org/content/10.64898/2026.03.19.712954v2.full ; BioReason-Pro 2: https://github.com/NVIDIA-BioNeMo/BioReason-Pro-2
- CAFA6 GOAlpha first place (public indexed summary, not full writeup): https://www.kaggle.com/competitions/cafa-6-protein-function-prediction/writeups/1st-place-solution-for-the-cafa-6-protein-function — multi-source learning-to-rank; not reproduced. Other ranks and the entirety of bib.txt were not exhaustively audited.
- CAFA-evaluator: https://pmc.ncbi.nlm.nih.gov/articles/PMC10965419/ ; CLI: https://pypi.org/project/cafaeval/.

## Fine-tuning review seven stages

Data preparation: implemented core cleaning/group split and optional precomputed evidence joins; raw GOA/structural mapping pending. Initialization: ESM model and optional LoRA/T5. Environment: explicit device, shell runner, pinned model revisions; package version lock and HPC profiling pending. Training: independent supervised classifier; optional instruction comparator. Evaluation: internal metrics and official external CLI, fixture tested only. Deployment: reproducible shell entry point, not a validated service. Monitoring: run manifests and logs; real drift/production monitoring pending. Reverse function-to-sequence retrieval and de novo design are distinct tasks, intentionally not claimed.
