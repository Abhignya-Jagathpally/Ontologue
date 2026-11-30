# Current claim (fair panel)

**Panel:** `contemporary-01-bioreason2-historical-IA` (6,112 proteins; historical locked IA)

**Leader (three-aspect fair means):** `dgpro-max` — IA-Fmax **0.656**, Fmax **0.696**

**Any fair three-aspect comparator beats dgpro-max?** **No.**

**SOTA established:** **false**

## Leaderboard (mean IA-Fmax)

| method | IA-Fmax | Δ | tag |
|--------|---------|---|-----|
| dgpro-max | 0.656 | — | baseline |
| sharp | 0.622 | −0.034 | |
| gogpt-ep75 | 0.619 | −0.037 | |
| InterLabelGO+ | 0.576 | −0.080 | `label_leakage_risk` |
| dgpro | 0.572 | −0.084 | |
| DeepGO-SE | 0.566* | n/a | `namespace_limited_MF` (*MF-only; not fair 3-aspect*) |
| SPROF-GO | 0.542 | −0.114 | |
| ProteInfer | 0.504 | −0.152 | |
| DeepGOPlus | 0.488 | −0.168 | |
| HiGO-R2 | 0.470 | −0.186 | |
| DIAMONDScore | 0.360 | −0.296 | control |
| NaiveFrequency | 0.244 | −0.412 | control |

## Still blocked

- GOAlpha — `blocked_docker` (extract ready ~25 GiB; Apptainer exec/userns fails)
- TraceGO — `blocked_panel_mismatch`
- ProtBoost — `blocked_missing_weights` (upstream 404)
- BioReason-Pro native — `blocked_unmatched_execution` (distinct from scored gogpt-ep75)

Agent notes: `verification/agents/`. PhD worktrees: `verification/PHD_AGENTS.md`.
