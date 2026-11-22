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
- **Wave 1 (in progress):** literature agents (A-E) writing to
  `research_workspace/literature/`; code agents (F, G) writing
  `pipeline/data_loading.py` + `pipeline/data_preprocessing.py` +
  `pipeline/data_balance.py` and `pipeline/go_vocabulary.py` +
  `pipeline/instruction_formatting.py`.
- **Wave 2:** not started.
- **Wave 3:** not started.
- **Wave 4 (GPU smoke test):** not started.
- **Wave 5 (visualization/report):** not started.
