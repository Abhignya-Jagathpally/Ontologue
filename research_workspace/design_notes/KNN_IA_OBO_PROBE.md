# knn IA/OBO probe (2026-11-26)

## OBO
- PFA `go-basic_gogpt.obo`: live terms **43248**
- Ours `go-basic.obo`: live terms **38092**
- Intersection **37200**; only-PFA **6048**; only-ours **892**
- Same `name` on intersect: **35523/37200**

## IA
- PFA `IA.txt`: n=43248 mean=2.7953
- Ours: IA computed from train annotations via Clark–Radivojac in `GeneOntology.compute_ia` (not the shipped PFA table).
- RESEARCH_PLAN note: *Never mix in a shipped IA.txt* blindly — but for **parity vs HiGO-R2 bar 0.7206**, scoring must use the **same IA + OBO + label closure** as PFA's compare_paper harness.

## Implication for novelty
Do **not** claim neural composition beats HiGO-R2 until either:
1. knn_sharp rescored with PFA IA/OBO/TV2 labels lands within 0.01 of 0.7206, or
2. we publish a matched-protocol number and stop citing 0.7206 as the identical bar.

Next: optional eval path `go.ia_source: pfa_ref` + symlink PFA OBO for parity-only runs (metric integrity), keep train-estimated IA for *our* scientific claims on gogpt_primary_v1.
