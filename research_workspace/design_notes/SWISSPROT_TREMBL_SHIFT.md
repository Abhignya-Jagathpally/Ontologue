# Swiss-Prot → TrEMBL / A0A shift (goal.md data realism)

**Date:** 2026-11-26  
**Role:** Design note for novelty hypothesis **H5** (curation shift). Triangulation emits A0A vs non-A0A strata automatically (`pipeline/triangulation.py`).

## 1. Empirical composition (prior UniProt REST probe)

| Split | A0A fraction | Interpretation |
|---|---|---|
| GO-GPT train | ~5.5% A0A | Swiss-Prot–heavy curated mass |
| bioreason-pro-test | ~61% A0A | TrEMBL-leaning / incomplete curation |

A0A accessions are predominantly TrEMBL (unreviewed). Inactive/merged ACs also appear in test — homology DB must tolerate missing IDs.

## 2. Why this breaks naive models

- Lit-only methods (GORetriever Swiss-Prot curated papers) **under-cover** A0A → prefer GOAnnotator-style TrEMBL-aware retrieval only as conditional arm.
- Frequency / TRIV priors fit Swiss-Prot term skew; rare terms on TrEMBL test look different.
- Near-duplicate homology still strong (hit rate ~97%) but **annotation depth** and organism mix shift.

## 3. What we do (not reinvent)

| Lever | Status |
|---|---|
| knn_sharp on train∪val | Live — homology bar |
| InterLabelGO+ \(w(\overline{\mathrm{ID}})\) | Live — continuous fusion for mid/no-hit |
| Semantic GO queries (+ STAR-GO-lite) | Live — less dependent on Swiss text |
| Triangulation `by_curation_proxy` A0A/non-A0A | Live — H5 pattern flag |
| GOAnnotator lit arm | Candidate — only where text exists |
| SwissProt-only pretrain as headline | **Rejected** (GO-GPT ablations: no help as claim) |

## 4. Decision rule for H5

After a triangulated test eval:

- If primary Δ IA-Fmax on A0A ≥ non-A0A lift vs knn → claim shift mitigation.  
- If only non-A0A improves → do **not** claim TrEMBL generalization.  
- Report both strata in RESULTS; never pool-only.

## 5. Next measurement

Populate from `triangulation_test.json` pattern_flags `H5_*` after small/full run.
