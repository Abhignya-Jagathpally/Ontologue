# Ontologue Evidence Routing — run status

Live log: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_evidence_routing/nohup_resume.out`

## Completed
| Stage | Result |
|---|---|
| unit tests + smoke | OK |
| pilot-01 | audit → **fallback** (BP/CC/MF) |
| ontologue-01 develop | audit → **global** (BP/CC/MF) |
| ontologue-01 external | **complete** (CAFA eval + paired CIs) |

## In progress
- coarse-01 and remaining ablations (`no_graph`, `mean`, `natural_only`, `no_protection`, `remote`, `seed23`)

## Ops notes
- Storage quota hit mid-external export once (496G cap); freed unused BioReason structures HF cache + pilot residue cache, then resumed.
- MMseqs2 host incompatibility with `cluster-mode 1` under linclust: PATH wrapper injects `--single-step-clustering 1` without changing locked sources.
- `Ontologue/logs_results` → storage symlink.
