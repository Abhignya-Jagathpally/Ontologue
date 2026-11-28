# RESULTS

Date: 2026-11-28 (SOTA claim finish path) / 2026-11-26 (phase1_full_tri E2E) / 2026-11-26 (SOTA plan / knn_sharp) / 2026-11-25 (HiGO-R3) / 2026-11-22 (Wave-5)

## 0. SOTA claim finish (2026-11-28) — **no SOTA claim**

| Item | Status |
|---|---|
| knn parity vs PFA 0.7206 | **Bounded residual** (−0.023); internal bar **0.6974** — `KNN_PARITY_BOUND.md` |
| Iter5 rare∩blind prefer | Val selects pure IL; test IA-Fw **0.7006** (Δ vs IL = 0) — `RARE_BLIND_ITER5.md` |
| Best primary (iter3) | **0.7021** vs HiGO-R2 **0.7178** (gap −0.0157) |
| `claim_gate` | `sota_claim_allowed=false` — bundle at `.../phase1_sota_claim_bundle/` |
| LoRA persistence | Verified reload via `pipeline/predict_v2.py` (iter2 adapters) |
| Release scaffold | `release/README.md` + `MODEL_CARD.md` — forbids SOTA sentence until gate passes |

## 0a. phase1_full_tri — full E2E triangulated (2026-11-26, seed=42)

**Stack:** knn_sharp T5_k50_g0_na → frozen ESM2-35M HPSA + STAR-GO-lite E5 label_text → InterLabelGO+ primary (hard-bin ablation). Train 122917 / val 6469 / test 8630. **No SOTA claim** (`claim_gate` passed=false).

| Split | Fw_mean (HPSA) | IA-Fw primary | vs HiGO-R2 0.7178 | vs knn_R2 0.7206 | vs GO-GPT beam 0.6866 |
|---|---|---|---|---|---|
| val | 0.5092 | **0.6140** | — | — | — |
| test | 0.4669 | **0.6889** | **−0.0289** | −0.0317 | +0.0023 |

Test per-NS primary IA-Fmax (IL>hard):

| NS | primary | knn | HPSA | hard-bin | IL>hard |
|---|---|---|---|---|---|
| MFO | **0.7202** | 0.7137 | 0.4917 | 0.7114 | True |
| BPO | **0.6302** | 0.6128 | 0.3233 | 0.6350 | False |
| CCO | **0.7164** | 0.7154 | 0.4439 | 0.7096 | True |

Val gate PASS (Fw≥0.35). Triangulation: H2/H5 supported; H3 ok on MFO/BPO, CCO hi-ID regresses vs knn. Details: `research_workspace/design_notes/RESEARCHER_NOVELTY_TRIANGULATION.md` §4. Artifacts under `.../runs/phase1_full_tri/`.

## 0. HiGO-R3 / SOTA-plan status (current)

**Replace-not-add complete:** single `main.py` + `configs/phase1.yaml`; Wave-5 STLE/ForwardHead metric path retired; inverted `pos_weight` deleted; per-namespace Fmax only.

**Data contract (`loader_contract=gogpt_primary_v1`):**
- Train labels/sequences = `wanglab/gogpt-training-data`
- Test = `wanglab/bioreason-pro-test-data`
- BioReason-Pro-v2 = **feature-join only** for `ectended_Data_Table.txt` columns
- SFT/RL reasoning corpora = **out of metric path**

**Metric spine:** DIAMOND `knn_sharp` T5_k50_g0_na → frozen ESM2-35M HPSA (InterPro/taxon/MCM) → **hard identity-bin blend** (no learned stacker). Baselines: mean-pool + TRIV-3 every eval.

**2026-11-26:** metric-path prior switched to HiGO-R2 `knn_sharp` (DIAMOND, train∪val, T5_k50_g0_na). Plain bitscore MMseqs prior retired from the live path.

### Sharpened kNN alone (full test) — gogpt_primary_v1, cafaeval-style

Artifact: `runs/phase1_full/knn_sharp_cafaeval.json`. See `KNN_GAP_DIAGNOSIS.md`.

| Model / bar | Metric | Score |
|---|---|---|
| HiGO-R2 knn alone (PFA ref) | IA-w Fmax mean (test) | **0.7206** |
| **HiGO-R2 (SOTA)** | IA-w Fmax mean (test) | **0.7178** |
| **knn_sharp alone (this repo)** | IA-Fw mean (test) | **0.6974** |
| Gap vs R2 knn | | **−0.023** |

Test per-namespace (`knn_sharp` T5_k50_g0_na, hit_rate 97.1%):

| NS | IA-Fmax |
|---|---|
| MFO | 0.734 |
| BPO | 0.625 |
| CCO | 0.733 |

**Notes:** Val self-exclusion fixed (fair val IA-Fw 0.603). Scorer bugs fixed (no-GT precision leak; no per-NS top-1500). Remaining −0.023 vs PFA likely IA/OBO/vocab/TV2 label rules — documented. **No SOTA claim** (`claim_gate.json` passed=false).

### Small go/no-go — PASS (earlier HPSA run)

See `research_workspace/design_notes/SMALL_GONOGO.md`. Val Fw_mean **0.4334** (≥ 0.35).

---

## 1. Status (legacy Wave-5 narrative)

Phase I pipeline is built and verified end-to-end through all 9 stages, on both `configs/base.yaml` (200-row smoke/plumbing check, Section 3) and `configs/full.yaml` (the real datasets — 105,818 train / 12,066 val / 8,528 test rows after cleaning/split, Section 3b). **Section 3's numbers are superseded by Section 3b** and are kept only as a record of the first plumbing-check run, not as a result in their own right. Section 3b's numbers are a first real-scale pass, not a tuned/final result — no SOTA claim is being made. **Wave-5 `phase1_full_lora` is unscorable — see V2_DIAGNOSIS.md; replaced by HiGO-R3 above.**

An earlier version of this document (and of the project's own README/final summary) reported only the Section 3 smoke numbers as if they were the real run. They weren't: `configs/base.yaml`'s `debug_max_rows: 200` cap was silently still active, throwing away 99.8%/97.7% of the real train/test data. That was a mistake, caught by the user, not a deliberate scoping decision — see `configs/full.yaml` and Section 3b for the fix.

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

## 3. Smoke-scale results (superseded by Section 3b — kept as a record only)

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

## 3b. Full-scale results (`configs/full.yaml`, the real datasets)

Source: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full/eval_metrics.json`, run `phase1_full`, `configs/full.yaml`, no `debug_max_rows` cap, 3 epochs, GO-term vocabulary size **30,116** (`train_result.json`). After dedup (`train` 120,143→117,884, `test` 8,630→8,528) and the homology-aware carve-out: **105,818 train / 12,066 val / 8,528 test** rows.

| Split | Model | Fmax | Smin | AUPR | AUC | MCC |
|---|---|---|---|---|---|---|
| test | mean_pool_baseline | 0.1339 | 26.2844 | 0.0073 | 0.5327 | 0.0055 |
| test | triv3_baseline | 0.1598 | 25.2112 | 0.0034 | 0.5000 | 0.0000 |
| val | mean_pool_baseline | 0.1475 | 37.9553 | 0.0051 | 0.5154 | 0.0031 |
| val | triv3_baseline | 0.1765 | 36.7018 | 0.0025 | 0.5000 | 0.0000 |

`cafaeval` status: still `"skipped_no_obo"` — no OBO file is configured yet, same gap as the smoke run. `forward_head`/`reverse_retriever` were not scored, same reason as Section 3 (`forward_head_status: skipped_needs_raw_sequences`).

TRIV-3 still edges out the 3-epoch `mean_pool_baseline` on Fmax (test: 0.1598 vs 0.1339; val: 0.1765 vs 0.1475) — closer than at smoke scale, but still ahead, for the same underlying reason: TRIV-3's frequency-ranked guess directly exploits a GO-term distribution that is extremely imbalanced even at this scale (`data_balance_report.json`: 13 of 30,116 terms are "balanced," 30,103 are not; the top term `GO:0005575` alone appears in 71,562 of 105,818 training rows). A linear probe over PCA-reduced pooled embeddings is a weak baseline by design — the point of Section 3/3b is to make this comparison automatic and visible, not to claim the probe should win.

### Why `no_hit` dominated at smoke scale, and what actually happens at full scale

This was a direct user question. Traced in `pipeline/data_preprocessing.py`'s `_mmseqs_best_identity`/`_homology_stratified_split`: the `mmseqs easy-search` call itself uses mmseqs2's own defaults (sensitivity `-s 5.7`, e-value `1e-3`, no coverage filter) — nothing in the invocation was misconfigured. The real cause was upstream: at smoke scale, every test sequence was searched against only the **180-row** `train_final` split, so a random test protein essentially could never find a passing hit — `no_hit` was 172/199 (86%) of test.

At full scale, test sequences are searched against the real **105,818-row** train reference, and the identity-bin counts change completely:

| Split | lt30 | 30_50 | 50_80 | ge80 | no_hit |
|---|---|---|---|---|---|
| test (n=8,528) | 0 | 0 | 0 | 8,281 | 247 |
| val (n=12,066) | 0 | 0 | 0 | 10,133 | 1,933 |

`no_hit` drops to 2.9% of test — confirming it was a reference-set-size artifact, not a bug. But the real finding underneath that is more important: **97.1% of test proteins have ≥80% sequence identity to a training protein**, with **zero** test proteins landing in the 30–80% intermediate-identity range on either split. This is not a new problem this pipeline introduced — it is exactly the train/test homology memorization `research_workspace/GUARDRAILS.md` already documents from the prior repos' work on this same dataset pairing ("GO-GPT/BioReason-Pro's strong published numbers are substantially homology memorization — 96% train/test overlap — not generalization"). This run measures that directly rather than inheriting it as a secondhand warning: any Fmax number on this exact train/test split should be read as including a large easy-homolog component, not treated as evidence of generalization, until a stricter identity-capped split (e.g. excluding `ge80` test rows, or re-splitting with a tighter cluster threshold) is run as a follow-up.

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
- Stage 9 (`pipeline/visualize.py`) is now implemented and verified on both `configs/base.yaml` and `configs/full.yaml`.
- **New, from the full-scale run (Section 3b):** 97.1% of test proteins have ≥80% identity to a training protein. Any Fmax measured on this exact split should be read with that in mind. A real follow-up would re-split (or report a stratified Fmax) at a tighter identity cap so an easy-homolog result isn't mistaken for a generalization result.
- `configs/base.yaml` is now explicitly labeled a plumbing-check-only config in its own header comment; `configs/full.yaml` is the config whose numbers are allowed to be reported as results.
- `pipeline/feature_extraction.py` now caches embeddings to disk (keyed by encoder checkpoint + split content hash) under `ontologue_phase1/cache/`, and `pipeline/esm_encoder.py` truncates sequences to 1022 residues (ESM2's actual trained context) — needed once real data revealed outlier-length sequences that otherwise triggered a 118GB attention-mask allocation at `batch_size=256`.
