# Ontologue-GOAlpha claim status

## Proposed model package
`Ontologue-v2/ontologue_goalpha/` — `EvidenceRouter` + `IdentityWeightedFusion` + `DomainEvidenceArm` + `NeighborTransferArm` (FAISS HNSW) + `ScalarLTR`.

Comparisons: `Ontologue-v2/comparisons/` (kept separate).

## Best cafaeval IA-Fw
**0.7066** (packaged FAISS-HNSW neighbor transfer + LTR). HiGO-R2 **0.7178** (gap **−0.0112**). GO-GPT beaten.

**sota_claim_allowed: False** — do not release a SOTA claim.

## Entry
```bash
python scripts/run_goalpha_package.py
python comparisons/run_multi_metric_board.py
```
