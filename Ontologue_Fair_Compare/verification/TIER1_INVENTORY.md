# Tier-1 checkpoint inventory (2026-11-30)

| Method | Local asset | Notes |
|--------|-------------|-------|
| SPROF-GO | `/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/SPROF-GO` | Prior Ontologue-PK run log shows `script/` predict + diffusion; reuse weights under `model/` |
| DeepGOPlus | `/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/deepgoplus` | `deepgoplus-src` + `data` |
| DeepGO-SE | `/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/deepgo2` | `deepgo2-src`, `predict_mf_only.py` |
| InterLabelGO+ | Ontologue-PK `runs/g1_interlabelgo_forecast_repaired/` | Prior preds exist on a **different** panel; must re-infer or remap IDs; tag `label_leakage_risk` |
| HiGO-R2 | `~/PFA/cafa6/data/serve` + `runs/stacker_tv` | Serve assets present |
| TraceGO | Ontologue-PK `runs/e3_tracedecoder_*` | Forecast checkpoints exist; remap to panel IDs required |
| ProteInfer | **missing** | Only found `proteinfer_conda_requirements.yml` under protnote; mark `blocked_missing_weights` |
| Naive / BLAST / DIAMONDScore | build from panel + sharp ref DB | Cheap controls; DIAMOND on PATH via competitive env |

Do not train from scratch. Do not modify Ontologue_Research.
