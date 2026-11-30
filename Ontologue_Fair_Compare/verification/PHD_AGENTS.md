# PhD-track agents (fair compare unblock)

Started: 2026-11-30. Shared panel + claim boundary; no Ontologue_Research edits; no fabricated preds.

| Track | Worktree | Branch | Goal |
|-------|----------|--------|------|
| DeepGOPlus | `.../worktrees/deepgoplus` | `fair-phd-deepgoplus` | Install TF (or TF-compatible runtime), run on frozen panel, score |
| DeepGO-SE | `.../worktrees/deepgose` | `fair-phd-deepgose` | Recover BP/CC weights or permanent block with evidence; MF-only not enough |
| GOAlpha | `.../worktrees/goalpha` | `fair-phd-goalpha` | Apptainer/Singularity or non-Docker path; else keep `blocked_docker` |
| Weights hunt | `.../worktrees/weights_hunt` | `fair-phd-weights_hunt` | TraceGO / ProteInfer / ProtBoost / BioReason-Pro native — find weights or document permanent block |

Worktree root: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_fair_compare/worktrees/`

Coordinator merges scores into `Ontologue_Fair_Compare/leaderboard.tsv` after agents finish.
