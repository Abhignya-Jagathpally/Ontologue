# Ontologue Fair Compare

Fair multi-model GO comparison against locked **dgpro-max** on the contemporary-01 BioReason-Pro 2 panel.

## Layout

| Path | Role |
|------|------|
| `configs/panel.yaml` | Frozen queries/truth/OBO/IA hashes |
| `registry/models.tsv` | bib.txt + goal.md triage |
| `QUEUE.md` | Next Tier-1 jobs |
| `leaderboard.tsv` | Official means under identical cafaeval |
| `scripts/` | import + score helpers |
| `/mnt/storage/.../ontologue_fair_compare/` | predictions, scores, logs |

## Parity check (Tier-0)

```bash
cd Ontologue_Fair_Compare
PYTHONPATH=. python scripts/import_existing.py --config configs/panel.yaml
PYTHONPATH=. python scripts/score_tsv.py --config configs/panel.yaml --all-imported
PYTHONPATH=. python scripts/update_leaderboard.py --config configs/panel.yaml
```

## Loop

`scripts/loop_fair_compare.sh` emits `AGENT_LOOP_TICK_fair_compare` every 10 minutes.
Each tick should advance one queued model outside Ontologue_Research.
