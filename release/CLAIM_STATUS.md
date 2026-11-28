# Claim status (auto)

**sota_claim_allowed:** `False`  
**passed:** `False`  
**claim IA-Fw mean:** `0.7006422532770119`  
**HiGO-R2 bar:** `0.7178`  
**internal knn bar:** `0.6974`  
**PFA-TV2 knn (disclaimer only):** `0.7206`

## Ablations (IA-Fw mean)

| Arm | Score |
|---|---|
| full primary (iter3 ref) | 0.7021 |
| −knn prior (HPSA-only) | 0.5195 |
| −InterLabelGO+ (hard-bin) | 0.6938 |
| −LoRA (iter1 frozen) | 0.7006 |
| −fusion (knn-only) | 0.6974 |

## Verdict

SOTA claim **NOT** allowed. Report numbers honestly; do not package as beating HiGO-R2.

See `KNN_PARITY_BOUND.md` and `goal.md`.
