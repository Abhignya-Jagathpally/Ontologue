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
- **Wave 2 (starting):** esm_encoder.py+feature_extraction.py+feature_selection.py;
  model.py+peft.py; auxiliary_heads.py+clustering.py.
- **Wave 3:** not started.
- **Wave 4 (GPU smoke test):** not started.
- **Wave 5 (visualization/report):** not started.
