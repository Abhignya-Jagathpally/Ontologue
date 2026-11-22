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
- **Wave 3:** not started.
- **Wave 4 (GPU smoke test):** not started.
- **Wave 5 (visualization/report):** not started.
