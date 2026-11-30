# ProtBoost — fair panel status

**Status:** `blocked_missing_weights` (models unavailable; permanent until authors re-host or full retrain)  
**Panel:** `contemporary-01-bioreason2-historical-IA`  
**Leakage tag:** n/a (unscored)

## Verdict

Released ProtBoost **code** exists; released **trained artifacts are gone**. No local weights. Cannot score without training from scratch (disallowed) or fabricating preds.

## Evidence

1. **Paper / repo:** Chervov et al., arXiv:2412.04529;  
   https://github.com/btbpanda/CAFA5-protein-function-prediction-2nd-place  
   README + `Download.ipynb` host artifacts on Yandex Object Storage with an explicit **6-month retention** warning (“After that, you will need to compute it by yourself”).

2. **Cloud probe (2026-11-30):** HTTP **404** for representative URLs, including:
   - `https://storage.yandexcloud.net/cafa5embeds/boostpreds/pb_t54500_cond/model_0.pkl`
   - `https://storage.yandexcloud.net/cafa5embeds/gcn/bp/checkpoint.pth`
   - `https://storage.yandexcloud.net/cafa5embeds/sub/submission.tsv`

3. **Local hunt:** no `*protboost*` / `*btbpanda*` / CAFA5-2nd-place model trees under home, PFA, or `ontologue_*` storage paths. Literature audit (`08_bib_coverage_audit.md`) already listed ProtBoost as **MISSING**.

4. Retrain would need Kaggle CAFA5 data + RAPIDS/PyTorch stack + large GPU time — out of scope for fair-compare “reuse checkpoints; do not train from scratch.”

## Predictions / metrics
None. No fabricated TSV. `Ontologue_Research/` not edited.
