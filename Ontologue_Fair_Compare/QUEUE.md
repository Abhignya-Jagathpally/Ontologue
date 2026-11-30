# Fair-compare queue (Tier-1 first)

Panel: `contemporary-01-bioreason2-historical-IA` (frozen). One model per loop tick.

## Done (Tier-0 import)

- [x] dgpro-max (baseline)
- [x] dgpro
- [x] sharp
- [x] embedding
- [x] semantic
- [x] semantic-shuffled
- [x] gogpt-ep75

## Done (Tier-1 / controls)

- [x] **SPROF-GO** — scored (IA-Fmax 0.542)
- [x] **Naive / BLAST-best-hit / DIAMONDScore** — DIAMONDScore + NaiveFrequency scored

## Next (reuse checkpoints; do not train from scratch)

See also `verification/TIER1_INVENTORY.md`.

1. [x] **HiGO-R2** — `~/PFA/cafa6/data/serve` + `runs/stacker_tv/l3_c0` (`scripts/run_higo_r2.py`)
2. [x] **InterLabelGO+** (scored; tag `label_leakage_risk`) — Ontologue-PK / InterLabelGO+ weights; tag `label_leakage_risk` (`scripts/run_interlabelgo.py`)

## Blocked (record only)

- [x] DeepGOPlus — **scored** (IA-Fmax 0.488)
- DeepGO-SE — `blocked_incomplete_weights` (only MF `terms.pkl` under deepgo2/data; no BP/CC checkpoints)
- TraceGO — `blocked_panel_mismatch` (e3_tracedecoder head is forecast MF-only vocab, not full-panel GO)
- ProteInfer — `blocked_missing_weights`
- GOAlpha — `blocked_docker`
- ProtBoost — models unavailable
- BioReason-Pro native full stack — unmatched execution

## Rules

- Stay outside `Ontologue_Research`
- Same cafaeval / OBO / IA as `configs/panel.yaml`
- Update `leaderboard.tsv` after each successful score
- Mark QUEUE items `[x]` when scored or permanently blocked with reason
