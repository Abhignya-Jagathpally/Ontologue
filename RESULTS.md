# RESULTS

Date: 2026-11-22

## 1. Status

Phase I pipeline is built and verified end-to-end through Stage 8 of 9 (Stage 9, `visualize.py`, was still landing as of this writing) on `configs/base.yaml`; every number below comes from a single smoke-scale debug run (`debug_max_rows: 200`, 180 train rows after split, 1 epoch) and is **not** a real experiment — no SOTA claim, no architecture claim, and no "X beats Y" research claim is being made anywhere in this document.

## 2. What was built

- **Data loading / preprocessing / balance** — real HuggingFace sources (`wanglab/gogpt-training-data`, `wanglab/bioreason-pro-test-data`), MMseqs2 identity-stratified splitting, GO-term-frequency balance report. `pipeline/data_loading.py`, `pipeline/data_preprocessing.py`, `pipeline/data_balance.py`, `pipeline/go_vocabulary.py`.
- **Instruction formatting** for the text2text path. `pipeline/instruction_formatting.py`.
- **ESM2 encoder** (frozen `facebook/esm2_t12_35M_UR50D`, optional LoRA q,v/r=8) + **static PCA feature selection** (95% explained-variance-ratio rule, non-learned). `pipeline/esm_encoder.py`, `pipeline/feature_extraction.py`, `pipeline/feature_selection.py`.
- **Model heads**: `MeanPoolBaseline`, `Triv3Baseline`, `ForwardHead` (instruction text2text on `google/flan-t5-small`), `ReverseRetriever`. `pipeline/model.py`.
- **PEFT** (decoder-side prefix/prompt tuning). `pipeline/peft.py`.
- **Auxiliary diagnostics**: signal-peptide head (honestly stubbed, not fit on real labels yet), UMAP + NMI/ARI/ASW clustering sanity checks. `pipeline/auxiliary_heads.py`, `pipeline/clustering.py`.
- **Training**: GO-vocabulary rebuild from the train split, BCE-trained `MeanPoolBaseline`, fitted `Triv3Baseline`/`ReverseRetriever`. `pipeline/train.py`.
- **Evaluation**: real Fmax/Smin/AUPR/AUC/MCC, `cafaeval` CLI integration (gated on a configured OBO), mandatory mean-pool/TRIV-3 side-by-side comparison table. `pipeline/evaluate.py`.
- **Alignment** (RAFT, built but not yet wired into `main.py`). `pipeline/alignment.py`.
- **Quantization**: real int8 PTQ (bitsandbytes/LLM.int8()-style) for the frozen encoder. `pipeline/quantization.py`.
- **Pruning**: honestly deferred stub (interface only, no experiments). `pipeline/pruning.py`.

## 3. Smoke-scale results (mandatory baseline comparison)

Source: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_smoke/eval_metrics.json`, run `phase1_smoke`, `configs/base.yaml`, `debug_max_rows: 200` (180 train rows after split), 1 epoch, GO-term vocabulary size 2261 (`train_result.json`). **All numbers in this table are smoke-scale and not representative of a real run.**

| Split | Model | Fmax | Smin | AUPR | AUC | MCC |
|---|---|---|---|---|---|---|
| test | mean_pool_baseline | 0.0193 | 19.4271 | 0.0586 | 0.5006 | -0.0002 |
| test | triv3_baseline | 0.1754 | 17.9058 | 0.0273 | 0.5000 | 0.0000 |
| val | mean_pool_baseline | 0.0165 | 18.7000 | 0.2104 | 0.4549 | -0.0391 |
| val | triv3_baseline | 0.2978 | 16.6771 | 0.1027 | 0.5000 | 0.0000 |

`cafaeval` status for this run: `"skipped_no_obo"` — no OBO file was configured, so the CAFA-style IA-weighted scoring path was not exercised.

Only `mean_pool_baseline` and `triv3_baseline` were scored this run. `forward_head` and `reverse_retriever` were not scored: per `train_result.json`, `"forward_head_status": "skipped_needs_raw_sequences"` — raw amino-acid sequences are not yet threaded through `features`, so the instruction text2text path has nothing to condition on, and the reverse retriever has no held-out scoring path wired up yet either.

The real, literal finding at this tiny scale: TRIV-3 beats the 1-epoch mean-pool baseline on Fmax, on both val (0.2978 vs 0.0165) and test (0.1754 vs 0.0193). This is not surprising: a linear probe trained for 1 epoch on 180 rows against a 2261-term vocabulary has had essentially no chance to learn signal yet, and TRIV-3's trivial frequency-based rule directly exploits the extreme term-frequency skew visible in `data_balance_report.json` (13 of 2261 terms are "balanced" in the 0.3–0.7 prevalence band; 2248 are imbalanced, and the five most frequent terms each appear in 93–127 of the 180 rows). This is the comparison this project's two prior repos (PFA, Ontologue-PK) kept skipping — every GUARDRAILS.md failed-architecture entry was allowed to stand on its own numbers without a mean-pool/TRIV-3 side-by-side. Here that comparison is produced automatically, every run, before any claim can be written down. It is a statement about run scale (1 epoch, 180 rows), not a negative result about the mean-pool architecture itself.

## 4. Quantization measurement

Source: `pipeline/quantization.py` (Wave 3). Real int8 PTQ (bitsandbytes `Linear8bitLt`, LLM.int8()-style, no retraining) applied to the frozen ESM2-35M encoder used for embedding extraction:

- Checkpoint size reduction: **3.93x**.
- Mean cosine similarity between pre- and post-quantization mean-pooled embeddings: **0.9997**.

This is an embedding-geometry sanity check (per `quantization.py`'s own in-code framing — "does int8 PTQ distort ESM2 embedding geometry"), not a measurement of downstream Fmax impact; no quantized-vs-full-precision baseline comparison on the eval metrics in Section 3 has been run yet.

## 5. Clustering diagnostics

Source: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_smoke/clustering_diagnostics.json`, same smoke run (180 proteins, embedding_dim 67 post-selection, k=3, projection method UMAP, selection method static PCA):

- NMI: **0.00519**
- ARI: **-0.01050**
- ASW: **0.12479**

These numbers are a sanity check only, per `pipeline/clustering.py`'s own framing ("SANITY-CHECK DIAGNOSTICS ONLY... never fed back into training," "a diagnostic reduction, not a biological claim"). They are not evidence about the model's quality or the feature selection's correctness on their own — at n=180 and k=3 (`n_distinct_go_labels`), near-zero NMI/ARI is expected noise, not a finding, and no claim should be built on this table alone without checking it against the task metrics in Section 3, which is the discipline `pipeline/clustering.py` and the architecture-novelty literature review both insist on.

## 6. Literature-informed design decisions

**01 — Fine-tuning/transfer/instruction (`01_finetuning_transfer_instruction.md`):** recommended `pipeline/model.py` center on (1) frozen ESM2 + LoRA(q,v,r=8) as the capacity point GUARDRAILS already found optimal, not a re-test of higher capacity; (2) a `ForwardHead` doing sequence→text generation (Prot2Text-V2-style) with hierarchy-constrained decoding; (3) a `ReverseRetriever` doing GO→sequence as nearest-neighbor retrieval, not a learned reranker. Per `PROGRESS.md` (Wave 2), `model.py` was built with exactly this four-object shape (`ESM2Encoder`/LoRA q,v,r=8, `MeanPoolBaseline`, `Triv3Baseline`, `ForwardHead`, `ReverseRetriever`); the recommendation against higher-capacity LoRA/DoRA was followed (not attempted this wave). Hierarchy-constrained decoding and `ForwardHead` SFT were not yet exercised — `forward_head_status: skipped_needs_raw_sequences` in this run's `train_result.json`.

**02 — Alignment (`02_alignment.md`):** recommended implementing RAFT first (no reward model, extends the one mechanism GUARDRAILS already found beats a learned alternative), holding DPO as a scoped follow-up, and not building RLHF/RLAIF at all. Per `PROGRESS.md` (Wave 3), `pipeline/alignment.py` implements RAFT and explicitly does not implement RLHF/RLAIF, matching the recommendation. It is "not yet wired into main.py — mechanically works but not scientifically meaningful until `forward_head` gets a real SFT pass," i.e. followed in code but not yet integrated into the staged pipeline or exercised against real metrics.

**03 — PEFT (`03_peft.md`):** recommended a `PEFTConfig` abstraction covering four isolated-variable modes (LoRA placement on MLP vs. q,v; LoRA depth/last-k layers; QLoRA at 650M/3B scale only; prompt/prefix tuning), each benchmarked against frozen mean-pool + TRIV-3. Per `PROGRESS.md` (Wave 2), `pipeline/peft.py` currently implements decoder-side prefix/prompt tuning; the full four-mode isolated-variable sweep (MLP-vs-qv placement, depth ladder, QLoRA at scale) has not been built yet — this is a gap relative to the literature review's recommendation, not something claimed as done.

**04 — Quant/pruning (`04_quant_pruning.md`):** recommended implementing PTQ-only int8 quantization for the frozen encoder now (disk/courtesy reasons, not an accuracy lever), and deferring QAT, GPTQ/AWQ, and all pruning to Phase II with only a stub interface. Per `PROGRESS.md` (Wave 3), `pipeline/quantization.py` implements exactly int8 PTQ via bitsandbytes (Section 4 numbers above) and `pipeline/pruning.py` is "honestly deferred" as a stub — followed as recommended. The review's own open question — whether int8 PTQ changes embedding geometry enough to look like signal — is partially addressed by the 0.9997 mean cosine similarity check, but has not yet been gated against the Section 3 Fmax/TRIV-3 comparison.

**05 — Architecture/novelty (`05_architecture_novelty.md`):** recommended static (non-learned) feature selection, a supervised SignalP-6.0-style signal-peptide head with residue-swap/shift controls (not raw attention), dropping structure-as-feature entirely for Phase I, and clustering strictly as a pre/post-selection sanity check never fed back into training. Per `PROGRESS.md` (Wave 2), `feature_selection.py` uses static PCA (95% EVR) as recommended; `clustering.py` is built diagnostics-only as recommended; the signal-peptide head in `auxiliary_heads.py` is "honestly stubbed — needs per-residue embeddings + localization labels threaded through in a later pass, not faked," i.e. the recommended supervised-with-controls design has not been implemented yet, only scaffolded. No structure channel (ProstT5, contact maps, SaProt, DPFunc) has been built, consistent with the recommendation to drop it for Phase I.

## 7. Guardrails compliance

No component built this wave reproduces an entry in `GUARDRAILS.md`'s failed-architecture table. Concrete examples:

- `pipeline/feature_selection.py` uses static PCA (95% explained-variance-ratio rule), not a learned selector — GUARDRAILS.md records four separate learned-selection failures (dense local-evidence router, learned 8-slot pooling, sparse autoencoder, stacker/re-ranker), all 0-for-4 at every capacity tested.
- `pipeline/clustering.py` is diagnostic-only by explicit code comment ("never fed back into training") — GUARDRAILS.md's router and two-expert MoE novelty-gate failures are both cases where cluster/routing signal was fed back into architecture or loss.
- `pipeline/peft.py` and `pipeline/model.py` use LoRA(q,v,r=8) as the reference PEFT configuration, not DoRA or higher-rank/all-layer LoRA — GUARDRAILS.md records "DoRA / high-capacity LoRA (r=16, all layers)" as no better than plain LoRA(q,v,r=8).
- `pipeline/model.py`'s `ReverseRetriever` is a nearest-neighbor retrieval design, not a learned reranker or MoE gate — GUARDRAILS.md records both the stacker/TV-twin reranker and the two-expert MoE novelty gate as losing on test despite winning on val.
- Every run of `pipeline/evaluate.py` prints the mean-pool/TRIV-3 comparison table in Section 3 before any other number is reported — directly implementing GUARDRAILS.md's "one discipline missing from every failed track."

## 8. Known gaps / next steps

- Per-residue embeddings and raw sequences (and `subcellular_location`/other raw-row fields) are not yet threaded through `features`, so the signal-peptide head in `pipeline/auxiliary_heads.py` and `ForwardHead` instruction SFT both remain inert/skipped this wave.
- `ForwardHead` has never been SFT'd — `train_result.json` records `forward_head_status: skipped_needs_raw_sequences`, so it was also excluded from the Section 3 evaluation.
- `pipeline/alignment.py` (RAFT) is built but not wired into `main.py`; it is "mechanically works but not scientifically meaningful" until `ForwardHead` gets a real SFT pass first.
- `pipeline/pruning.py` is deferred entirely — interface stub only, no pruning experiments, per the quant/pruning literature review's recommendation.
- `cafaeval` has not been exercised on real data — this run's `eval_metrics.json` records `"cafaeval": {"status": "skipped_no_obo"}` because no OBO file is configured yet.
- The full PEFT isolated-variable sweep recommended by `03_peft.md` (LoRA placement, depth, QLoRA at scale, prompt/prefix variants) has not been built — only decoder-side prefix/prompt tuning exists in `pipeline/peft.py` so far.
- Stage 9 (`pipeline/visualize.py`) was still landing as of this writing; `RUN_SUMMARY.md` and the `metrics_comparison_test.png`/`metrics_comparison_val.png` plots did not exist in the run directory at the time this document was written.
