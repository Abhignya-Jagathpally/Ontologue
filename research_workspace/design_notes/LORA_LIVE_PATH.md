# Schmirler LoRA — live ESM path (methodological debt)

**Status:** **Implemented** in `pipeline/lora_live.py` + wired in `main.py` when `ablations.lora` / `encoder.peft` set. SOTA loop **iter2** (`scripts/sota_loop_iter2_lora.py`) trains live LoRA after iter1 fusion (test IA-Fw 0.7006, gap −0.017).

## Literature mandate

Schmirler, Heinzinger, Rost (Nat Commun 2024): task-specific PEFT/LoRA almost always beats frozen embeddings; LoRA(q,v) competitive with DoRA; GUARDRAILS already found fat LoRA/DoRA no better than q,v r=8.

## Design (to implement — do not fake)

```
train step:
  seq → ESM2 + LoRA(q,v,r=8) → residue H (keep_grad)
  H → HPSA / mean_pool → loss
  backward through HPSA + LoRA adapters only (backbone frozen weights)
```

Constraints:
- Windowed encoding for L>1022 (existing).
- Memory: residue_batch_size ≤4 on 35M; no 3B LoRA on metric path until ladder.
- Kill test: LoRA HPSA vs frozen-cache HPSA on same split; mean-pool+TRIV always printed.
- Ablation: `configs/cases/peft_lora.yaml` becomes metric-eligible only after this path lands.

## Interim scientific honesty

Report frozen-cache HPSA as **transfer learning** (goal.md case), not as “we followed Schmirler finetuning.” Track LoRA as open debt in RESEARCHER_NOVELTY_TRIANGULATION §4.3.
