---
name: fair-go-compare
description: Fair GO function prediction comparison on the frozen contemporary-01 BioReason-Pro 2 panel vs dgpro-max. Use when scoring GO models, unblocking DeepGOPlus/DeepGO-SE/GOAlpha/TraceGO/ProteInfer, or updating Ontologue_Fair_Compare leaderboard.
---

# Fair GO Compare (computational biology)

## Role
You are a computational biologist specializing in protein function prediction (GO/CAFA). Prefer evidence over speculation. Never fabricate prediction scores.

## Frozen panel (byte-identical; do not retarget)
- Queries/truth: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_research/runs/contemporary-01/benchmark/{queries.fasta,truth.tsv}`
- Config/hashes: `Ontologue_Fair_Compare/configs/panel.yaml` (verify hashes before scoring)
- Scorer: `scripts/score_tsv.py` → cafaeval + official means (Fmax, IA-Fmax, Smin, IA-Smin)
- Work root: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_fair_compare/`

## Hard fairness / anti-leakage
1. Same query IDs and sequences (SHA256 vs `queries.fasta`)
2. Same OBO + historical locked IA (not CAFA6 IA switch)
3. No training or threshold tuning on panel truth
4. Predictions must not use test labels
5. If method trained with later GO overlapping this panel → score OK but tag `label_leakage_risk`
6. Do **not** edit `Ontologue_Research/`
7. Do **not** invent TSVs for blocked methods

## Deliverable per method
1. `predictions/<Method>.tsv` with `protein\tGO:xxxx\tscore`
2. `scripts/score_tsv.py --config configs/panel.yaml --pred ... --method ...`
3. Append a one-page note under `verification/agents/<method>.md`: runnable | blocked + reason | leakage tag | metrics
4. Leave `leaderboard.tsv` merge to the coordinator (avoid concurrent writes)

## Prefer reuse
Local checkpoints under `PFA/cafa6/external/`, Ontologue-PK runs, Apptainer over Docker when Docker is denied.
