# Off-metric cases (goal.md matrix)

These configs exercise goal.md requirements **without** replacing the metric path
(`knn_sharp` + frozen ESM2-35M HPSA + hard identity-bin blend).

| File | Case |
|---|---|
| `instruction.yaml` | Instruction text↔text |
| `peft_lora.yaml` | PEFT LoRA |
| `alignment_raft.yaml` | RAFT / alignment |
| `quant_ptq.yaml` | Post-training quantization |
| `prune.yaml` | Pruning (interface) |

Usage: merge overrides onto `phase1.yaml` only after `claim_gate` / knn parity work.
Never put SFT/RL reasoning corpora on the metric path.
