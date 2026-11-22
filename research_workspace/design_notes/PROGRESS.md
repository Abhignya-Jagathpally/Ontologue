# Phase I build progress

Driven by `/loop` (dynamic pacing). Each wave's agents write to disjoint
files only -- see the plan at
`/home/aj0486@students.ad.unt.edu/.claude/plans/please-start-a-loop-concurrent-papert-of-eaff4107-ce61-4730-869f-a27f6bac8baa.md`
for the full wave design and rationale.

## Infra

- Code lives in `/home/aj0486@students.ad.unt.edu/Ontologue/` (this repo).
- Heavy data/runs/checkpoints/venv live on
  `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/`
  (home disk is 99% full with only ~21GB free; that mount has 4TB free).
- Project venv: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/venv`

## Wave log

- **Wave 0 (done):** folder skeleton, `research_workspace/GUARDRAILS.md`,
  `requirements.txt`, `pipeline/config.py`, `main.py` (9-stage orchestrator,
  runs clean today with every stage printing "not implemented yet" until
  Waves 1-3 fill `pipeline/`), venv + torch/numpy/pyyaml installed.
- **Wave 1 (done):** all 5 literature reviews landed in
  `research_workspace/literature/` (01 finetuning/transfer/instruction, 02
  alignment, 03 PEFT, 04 quant/pruning, 05 architecture novelty), each
  cross-checked against `GUARDRAILS.md`. Both code agents landed
  `pipeline/data_loading.py`, `pipeline/data_preprocessing.py`,
  `pipeline/data_balance.py`, `pipeline/go_vocabulary.py`,
  `pipeline/instruction_formatting.py`. Verified end-to-end against the
  REAL `wanglab/gogpt-training-data` / `wanglab/bioreason-pro-test-data`
  HuggingFace datasets (network access works from this machine — no
  synthetic fallback needed in practice). Found and fixed a real field-name
  bug (`go_terms` -> `go_ids`) and a real train/test schema mismatch (GO
  ids as a list in train, a stringified list in test) — see
  `DATA_SCHEMA_NOTES.md`. Also found and fixed a YAML gotcha in
  `configs/base.yaml` (unquoted `30_50`/`50_80` were parsed as integers
  `3050`/`5080` by PyYAML's underscore-number rule). Installed the mmseqs2
  static binary (no root access on this box) so the pipeline now takes the
  real homology-aware identity-stratified split path, not the fallback —
  `source scripts/env.sh` puts it on PATH.
- **Wave 2 (done):** `esm_encoder.py` (frozen ESM2-35M + optional LoRA q,v/r=8),
  `feature_extraction.py`, `feature_selection.py` (static PCA, 95% EVR rule);
  `model.py` (MeanPoolBaseline + Triv3Baseline + ForwardHead/flan-t5-small +
  ReverseRetriever, built together per GUARDRAILS discipline) + `peft.py`
  (decoder-side prefix/prompt tuning); `auxiliary_heads.py` (signal-peptide
  head, honestly stubbed -- needs per-residue embeddings + localization
  labels threaded through in a later pass, not faked) + `clustering.py`
  (UMAP + NMI/ARI/ASW diagnostics, framed strictly as sanity checks).
  Full `main.py` run on `configs/base.yaml` verified end-to-end through
  Stage 8 on first try -- real ESM2-35M + real flan-t5-small + real PCA +
  real clustering, zero interface mismatches between the three agents'
  modules. Known gaps to close in a later wave (not blocking): per-residue
  embeddings and `subcellular_location`/raw-row fields aren't threaded
  through `features`, so the signal-peptide head and a possible InterPro
  grounding signal are currently inert; `MeanPoolBaseline`/`Triv3Baseline`/
  `ReverseRetriever` are built un-fit in `build_model` (no splits visible
  there) and must be `.fit(...)` by `pipeline/train.py`.
- **Wave 3 (done):** `train.py` (rebuilds the real GO-term vocabulary from
  the training split, trains `MeanPoolBaseline` with BCE loss, fits
  `Triv3Baseline`/`ReverseRetriever`, honestly skips `ForwardHead` SFT this
  wave -- needs raw sequences not yet threaded through `features`);
  `evaluate.py` (real Fmax/Smin/AUPR/AUC/MCC, a verified working `cafaeval`
  CLI integration gated on a real OBO being configured, and the mandatory
  side-by-side mean-pool/TRIV-3 comparison table); `alignment.py` (RAFT,
  not yet wired into main.py -- mechanically works but not scientifically
  meaningful until `forward_head` gets a real SFT pass); `quantization.py`
  (real int8 PTQ via bitsandbytes: 3.93x checkpoint size reduction, 0.9997
  mean cosine similarity vs the unquantized encoder) + `pruning.py`
  (honestly deferred stub per the literature review).
- **Integration fixes (me, after Wave 3 landed):** fixed a real bug where
  `pipeline/feature_selection.py` left `features["hidden_dim"]` stale at
  the pre-selection width (480) instead of the actual post-selection width
  (67) -- `train.py` had worked around this locally, but `clustering.py`
  and any future consumer would have hit the same mismatch, so fixed it at
  the source instead (now also exposes `pre_selection_hidden_dim`). Also
  fixed `clustering.py` reading `explained_variance_ratio`/`n_components`/
  `selection_method` from the wrong dict level (top-level `features` vs.
  the correct `features["train"]`), which had silently produced an empty
  pre-selection spectrum. Verified fix with a full, clean `main.py` run
  through all 9 stages (only Stage 9/visualize remains unimplemented).
- **Wave 4 (done, by hand not fanned out):** full supervised GPU run on
  `configs/base.yaml` confirms the GUARDRAILS.md discipline is now actually
  enforced end-to-end -- every run prints `mean_pool_baseline` vs
  `triv3_baseline` side by side on both val and test before any claim could
  be made. Real smoke-scale numbers (200 debug rows, 1 epoch, real ESM2-35M
  + real splits): TRIV-3 currently beats the 1-epoch mean-pool baseline on
  Fmax (test: 0.1754 vs 0.0193) -- expected and correctly surfaced, not
  hidden, for a model trained this briefly on this little data; this is
  exactly the comparison this project's two prior repos kept skipping.
- **Wave 5 (done):** `visualize.py` (grouped bar charts per split with
  Smin's axis explicitly inverted/annotated so "better" always reads the
  same direction, plus `RUN_SUMMARY.md` per run); `README.md` (accurate to
  what main.py actually does, including an honest note that main.py's own
  Stage 5 banner text is more aspirational than the current code since
  alignment/quantization/pruning aren't invoked from that stage yet);
  `RESULTS.md` (Ontologue-PK-style honest results doc, every number traced
  to a real run artifact, explicitly smoke-scale, cross-checks literature
  recommendations against what was actually built).
- **Final verification (me):** `python3 -m py_compile pipeline/*.py` clean
  across all 20 modules; a final `main.py --config configs/base.yaml` run
  completes all 9 stages with exit code 0 and real visualize.py output
  on disk. Phase I's core pipeline, as scoped by the approved 5-wave plan,
  is complete and verified. Further techniques from goal.md (ForwardHead
  SFT + RAFT once raw sequences are threaded through `features`, the
  supervised signal-peptide CRF, real cafaeval scoring once a real GO OBO
  is configured, DPO/RLAIF per 02_alignment.md's stated bars, the 4-mode
  PEFT ablation sweep per 03_peft.md, structured/unstructured pruning)
  remain deliberately deferred, each with a documented reason and
  pointer -- not oversights.
- **Follow-up: real full-scale run (user-flagged, 2026-11-22).** The user
  correctly called out that `configs/base.yaml`'s `debug_max_rows: 200` cap
  was still active in every "verified" run so far, throwing away
  99.8%/97.7% of the real `wanglab/gogpt-training-data` (120,143 rows) /
  `wanglab/bioreason-pro-test-data` (8,630 rows) datasets, and asked why
  `no_hit` dominated the identity bins. Fixed:
  - Added `configs/full.yaml` (no row cap, `batch_size: 256`, `epochs: 3`,
    its own `experiment_name`/`output_dir`); relabeled `configs/base.yaml`'s
    header comment as a plumbing-check-only config.
  - Added a disk cache to `pipeline/feature_extraction.py`, keyed by
    (encoder checkpoint, LoRA config, split content hash) -- verified via a
    real double-run on `configs/base.yaml` (first run computes+saves,
    second run loads from cache with identical shapes).
  - Real full-scale run first crashed: `pipeline/esm_encoder.py`'s
    tokenizer had no effective `max_length` (ESM2 uses relative position
    embeddings, so `truncation=True` alone was a no-op), and one real
    outlier-length sequence in the full training set triggered an attempt
    to allocate 118GB for its attention mask. Fixed by capping at 1022
    residues (ESM2's actual trained context, not an arbitrary number),
    with per-batch truncation-count logging.
  - Relaunched `main.py --config configs/full.yaml` on the idle GPU
    (`CUDA_VISIBLE_DEVICES=1`) in the background; completed all 9 stages,
    exit 0. Real numbers: 105,818 train / 12,066 val / 8,528 test rows,
    30,116-term GO vocabulary, `mean_pool_baseline` final loss 0.6444
    (3 epochs), test Fmax `mean_pool_baseline=0.1339` vs
    `triv3_baseline=0.1598`.
  - **Answered the `no_hit` question directly**: at full scale the test
    identity-bin counts are `{lt30:0, 30_50:0, 50_80:0, ge80:8281,
    no_hit:247}` -- `no_hit` drops to 2.9%, confirming it was a
    reference-set-size artifact (180 train rows at smoke scale), not a
    code/parameter bug. The real finding underneath: 97.1% of test
    proteins have >=80% identity to a training protein, matching
    GUARDRAILS.md's prior homology-memorization warning for this exact
    dataset pairing -- documented prominently in `RESULTS.md` Section 3b
    as a caveat on any Fmax number from this split, not hidden.
  - `RESULTS.md`/`README.md` updated: Section 3 (smoke numbers) marked
    superseded-but-kept-as-record; Section 3b added with the real numbers
    and the homology-memorization finding.
- **Wave 4 (GPU smoke test):** done (folded into the above -- `configs/base.yaml`'s original smoke run and now `configs/full.yaml`'s real run both enforce the mean-pool/TRIV-3 comparison).
- **Wave 5 (visualization/report):** done (`pipeline/visualize.py`, see above).
