---
language: en
tags:
  - protein-function
  - gene-ontology
  - esm2
  - lora
license: other
---

# Ontologue-v2 model card

## Claim status

**Does not beat HiGO-R2 SOTA as of the latest `claim_gate.json`.**

Do not copy marketing language from ESMBind / LoRA READMEs that implies a leaderboard win. Update this section only when:

```text
sota_claim_allowed: true
```

in the claim bundle (`phase1_sota_claim_bundle/CLAIM_STATUS.md`).

## Summary

Protein GO-term prediction stack:

1. HiGO-R2-style sharpened kNN prior (`knn_sharp` T5_k50_g0_na)
2. Frozen ESM2-35M (± Schmirler LoRA) → HPSA head + STAR-GO-lite label text
3. InterLabelGO+ score fusion (optional rare∩blind prefer overlay)

## Metrics (honest)

| Bar / run | IA-Fw mean (test) |
|---|---|
| HiGO-R2 | 0.7178 |
| Internal knn floor (gogpt_primary_v1) | 0.6974 |
| Best primary to date (iter3 per-NS LoRA) | ~0.7021 |

## Data

See `research_workspace/design_notes/DATA_CONTRACT.md`.

## Weights on disk

- `<run>/<NS>/best.pt` — HPSA
- `<run>/<NS>/lora_adapter/` — peft LoRA
- Fusion JSON — `winning_fusion.json` / `fusion_hyperparams.json`

Reload: `python pipeline/predict_v2.py --checkpoint ... --ns MFO`
