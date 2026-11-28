# knn parity bound (irreducible under gogpt_primary_v1)

**Status:** closed as **bounded residual**, not matched to PFA 0.7206.  
**Date:** 2026-11-28  
**Policy source:** `KNN_GAP_DIAGNOSIS.md`, `KNN_IA_OBO_PROBE.md`, parity run `knn_parity_pfa/knn_sharp_cafaeval_parity.json`.

## Numbers

| Protocol | Test IA-Fw mean | vs PFA knn 0.7206 |
|---|---|---|
| Our live OBO + train-estimated IA (`phase1_full/knn_sharp_cafaeval.json`) | **0.6974** | −0.0232 |
| PFA OBO + PFA IA.txt parity case (`knn_parity_pfa`) | **0.6961** | −0.0245 |

Aligning OBO+IA **does not** close the gap (Δ ≪ 0.001 between the two protocols). Residual causes remain: TV2 vs `gogpt_primary_v1` label rules, joint vs per-NS aspect prior, and/or scorer non-identity vs PFA `cafa6.knn_sharp.Scorer --verify`.

## Declared ε and bars

| Bar name | Value | Use |
|---|---|---|
| `internal_knn_bar` | **0.6974** | Homology floor for novelty H3 on **this** data contract |
| `higo_r2_knn_pfa_tv2` | 0.7206 | Cite only with “PFA TV2 protocol” disclaimer — **not** an identical-protocol bar |
| `higo_r2` | 0.7178 | Full HiGO-R2 SOTA claim bar (requires matched protocol **or** beating it under our scorer with multi-seed+Holm) |

**ε for “parity_within” on the PFA bar:** 0.01. Observed |gap| ≈ 0.023–0.025 ⇒ **parity_within_0.01 = false**. That failure is **accepted and documented**, not ignored.

## Exit criterion (plan todo `parity-knn-ia`)

Met by **written bound + claim_gate dual-bar wiring**: do not block neural composition on chasing 0.7206; do not pretend 0.6974 ≡ 0.7206.

## What still forbids a SOTA sentence

Beating `higo_r2` (0.7178) under cafaeval IA-Fw with multi-seed+Holm and ablations — see `scripts/claim_gate.py`. Internal knn floor alone is not a SOTA win.
