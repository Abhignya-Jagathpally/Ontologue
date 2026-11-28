# knn_sharp gap vs HiGO-R2 0.7206

## Latest (gogpt_primary_v1 + exclude_self_val + fixed scorer)

Artifact: `runs/phase1_full/knn_sharp_cafaeval.json` (2026-11-26)

| Split | IA-Fw mean | vs 0.7206 |
|---|---|---|
| val (fair, self-excl.) | **0.6026** | −0.118 |
| **test** | **0.6974** | **−0.023** |

Per-NS test: MFO **0.734** / BPO **0.625** / CCO **0.733** (cf. PFA knn MF 0.758 / BP 0.649 / CC 0.755).

Hit rate test **97.1%**; DB train∪val n=129,386; setting T5_k50_g0_na DIAMOND.

## Bugs found and fixed

1. **Val self-hits** in train∪val DB → bogus ~0.98 IA (fixed: `exclude_self_val`).
2. **Per-NS top-1500 densify** (PFA applies top-k on *joint* ontology only) → disabled for per-NS matrices.
3. **Precision over no-GT proteins** with homolog transfer → tanked MFO 0.71→0.29; precision now over **GT ∩ predicted** proteins only.

## Remaining ~0.023 test gap (documented, not ignored)

### Isolated (2026-11-26 probe — `KNN_IA_OBO_PROBE.md`)

| Artifact | PFA HiGO-R2 ref | Ours (live) |
|---|---|---|
| OBO | `go-basic_gogpt.obo` **2023-01-01**, live terms **43248** | `go-basic.obo` **2026-07-26**, live **38092** |
| Intersection | | **37200** (only-PFA 6048 / only-ours 892) |
| IA | shipped `IA.txt` n=43248 mean≈2.80 | train-estimated Clark–Radivojac on our vocab |

**This alone can move IA-Fmax by ≫0.01.** Citing 0.7206 as an identical bar without matching OBO+IA+label closure is a measurement error, not a model failure.

Still open:
- Train composition: gogpt-primary vs PFA TV2 (post-T0 strip).
- Aspect-norm on per-NS Y vs PFA joint prior.
- Scorer byte-identity vs `cafa6.knn_sharp.Scorer --verify`.

### Parity run result (2026-11-26) — `knn_sharp_cafaeval_parity.json`

Protocol: PFA `go-basic_gogpt.obo` (2023-01-01) + PFA `IA.txt`, same DIAMOND T5_k50_g0_na, gogpt_primary_v1 labels.

| Split | IA-Fw mean | gap vs 0.7206 |
|---|---|---|
| val | 0.6022 | −0.118 |
| **test** | **0.6961** | **−0.0245** |

Per-NS test: MFO 0.732 / BPO 0.624 / CCO 0.732.  
BPO IA coverage on vocab only **66.4%** (many train-vocab terms missing from shipped IA.txt).

**Conclusion:** Aligning OBO+IA **does not** close the gap. Residual is elsewhere: TV2 vs gogpt_primary label rules, joint vs per-NS aspect prior, and/or scorer non-identity.  

**Policy:** Treat **0.697 (our protocol knn)** as the internal homology bar for novelty H3. Cite 0.7206 only with explicit “PFA TV2 protocol” disclaimer. Do not block neural composition on chasing 0.7206.

**Exit criterion:** met as **written diagnosis** (parity run falsified OBO/IA-as-sole-cause).

## Data coverage (ectended)

Train: structure_path 94.8%, sites 44.7%, InterPro 95.5%, reasoning 0% (ignored).
