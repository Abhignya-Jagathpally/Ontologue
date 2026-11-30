# BioReason-Pro native full stack — fair panel status

**Status:** `blocked_unmatched_execution` (distinct from already-scored `gogpt-ep75`)  
**Panel:** `contemporary-01-bioreason2-historical-IA` (BioReason-Pro 2 external diagnostic)  
**Leakage tag:** if ever scored, expect **`label_leakage_risk` / cohort circularity** — this panel is the contemporary BioReason-Pro 2 diagnostic cohort; native SFT/RL were trained on BioReason-Pro v2 resources that overlap the same family of proteins/labels.

## Distinction from `gogpt-ep75`

| Entry | What it is | Panel status |
|-------|------------|--------------|
| **gogpt-ep75** | GO-GPT v2 epoch-75 decoder (`wanglab/gogpt` / gogpt-v2 ep75) — sequence→GO only | **Already scored** (IA-Fmax ≈ 0.619); Tier-0 import |
| **BioReason-Pro native** | Full stack: InterPro (+ STRING context) → GO-GPT → BioReason-Pro SFT/RL (Qwen3-4B + ESM3 + GO graph) via `predict.py` | **Not executed** on this panel |

Registry already records: *“native full stack not matched-executed; ep75 binary already scored as gogpt-ep75.”*

## Why not scored as a second method

1. **Local weights:** HF cache has `models--wanglab--gogpt` (+ datasets/structures/go-embeddings). No complete local snapshot of `wanglab/bioreason-pro-sft` or `wanglab/bioreason-pro-rl` (only incomplete hub locks under `~/.cache/huggingface`).
2. **Runtime gates:** official pipeline needs gated `EvolutionaryScale/esm3-sm-open-v1` (HF auth + license accept), live EBI InterProScan API (dominant wall-clock; not offline), and large GPU (A100 80GB recommended). Not matched in this worktree’s execution environment for a fair offline panel run.
3. **Fairness:** scoring the native stack on the BioReason-Pro 2 contemporary diagnostic without an independent holdout would not be a clean external comparator; GO-GPT ep75 already supplies the non-reasoning GO head on this panel.
4. Mission rule: only score a **different** native stack if truly available **without leakage** — not met.

## Predictions / metrics
None for native full stack. Do not duplicate `gogpt-ep75.tsv` under a BioReason-Pro name. `Ontologue_Research/` not edited; `leaderboard.tsv` not written.
