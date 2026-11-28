# Weight persistence (PhD reproducibility)

## Problem

Wave-5-era `pipeline/inference.py` documented that LoRA adapters were never saved. Ontologue-v2 **Schmirler live LoRA** (`pipeline/lora_live.py`) already calls `encoder.model.save_pretrained(lora_dir)` and stores `best.pt` with `lora_adapter` path.

## Artifacts (verified)

| Path | Content |
|---|---|
| `.../phase1_sota_iter2_lora/{MFO,BPO,CCO}/lora_adapter/` | peft adapter_config + weights |
| `.../phase1_sota_iter2_lora/{NS}/best.pt` | HPSA state_dict + metadata |
| `.../phase1_sota_iter1_fusion/winning_fusion.json` | InterLabelGO+ α/k/floor |

## Reproduction entrypoint

```bash
python pipeline/predict_v2.py \
  --checkpoint /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter2_lora \
  --ns BPO \
  --fusion-json /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_iter1_fusion/winning_fusion.json
```

Writes `<NS>/inference_snapshot.json` and copies fusion hyperparams next to the run.

Full GO-score reproduction (knn + HPSA + fusion) remains `main.py` / `pipeline/evaluate.py` Stage-8 — predict_v2 proves adapters reload without silent zero-init LoRA.
