# DeepGO-SE (deepgo2) — fair panel status

**Method:** DeepGO-SE / deepgo2 (`bio-ontology-research-group/deepgo2`)  
**Panel:** `contemporary-01-bioreason2-historical-IA` (frozen; hashes verified)  
**Date:** 2026-11-30  
**Status:** **scored MF-only** — tag `namespace_limited_MF`  
**Not** a fair three-aspect comparator vs `dgpro-max`.

## Verdict

Runnable released **MF** entailment ensemble only. BP/CC `.th` weights exist in the official `data.tar.gz` but could not be co-resident on disk under shared storage quota (concurrent `goalpha_extract`). Predictions cover **molecular_function only**.

Do **not** treat the cafaeval “mean” as a three-aspect official mean: `official_by_namespace.tsv` contains a single row (`molecular_function`). That value was blindly averaged over one namespace.

## Metrics (MF-only; historical locked IA)

| metric | value | scope |
|--------|------:|-------|
| Fmax | **0.608** | MF only |
| IA-Fmax | **0.566** | MF only |
| Smin | **4.513** | MF only |
| IA-Smin | **9.936** | MF only |

Source: `scores/DeepGO-SE/result.json` + `official_by_namespace.tsv`  
Prediction: `predictions/DeepGO-SE.tsv` (SHA256 `8727a09dc5da20798f4be3c85b82d2821ed140d00742507df844a8fc2daa0385`)  
Coverage: 6,112 / 6,112 query IDs; 104,998 rows (MF terms).

### Context vs panel baseline (not apples-to-apples)

`dgpro-max` three-aspect mean IA-Fmax = **0.656**. DeepGO-SE’s **0.566** is MF-only and must not be ranked as beating/losing on the full panel.

## Artifacts

| path | note |
|------|------|
| `predictions/DeepGO-SE.tsv` | MF predictions from official ensemble |
| `runs/deepgose/queries_preds_mf.tsv.gz` | raw predict_mf_only output |
| `runs/deepgose/queries_esm.pkl` | ESM2-3B embeddings cache |
| `scores/DeepGO-SE/` | cafaeval official outputs |
| `tmp/deepgo2/data/mf/deepgozero_esm_plus_{0,1,2,5,6,8}.th` | released MF weights |

## How run

1. Downloaded official `https://bio2vec.net/data/deepgo/deepgo2/data.tar.gz` (14.0 GiB; download.log 100%).
2. Stream-extracted MF ensemble only (6× ~860 MiB `.th`) after quota contention blocked full MF+BP+CC (~16.3 G).
3. Seeded `go.obo` / `go-plus.norm` / `terms.pkl` from PFA tree.
4. `predict_mf_only.py` via `venv_deepgose` (torch 2.5.1+cu121, dgl stub, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, `cuda:0`).
5. `scripts/score_tsv.py --config configs/panel.yaml --pred predictions/DeepGO-SE.tsv --method DeepGO-SE`.

## Tags

| tag | |
|-----|--|
| `namespace_limited_MF` | **yes** — not fair full-panel parity |
| `blocked_incomplete_weights` | lifted for MF; **still incomplete for BP/CC** three-aspect |
| `label_leakage_risk` | not asserted (released DeepGO-SE checkpoints; panel not used for training here) |
| `sota_established` | false |

## Remaining block for three-aspect

BP/CC weights are in the upstream tarball (`deepgozero_esm_plus_*` for bp/cc; ~0.9 G × 12). Re-extract when ≥12 G storage quota is free without racing other agents, then re-run full `predict.py` and replace the TSV for a fair three-aspect score.

## Non-actions

No panel training; no fabricated preds; no `leaderboard.tsv` write (coordinator merge); no Ontologue_Research edits.
