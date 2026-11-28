# Ontologue-v2 — release scaffold (Prot2Text / LoRA / ESMBind bar)

Clean entrypoints for a public package. **This scaffold does not claim SOTA.**

Check live gate before any “beats HiGO-R2” language:

```bash
cat /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_sota_claim_bundle/CLAIM_STATUS.md
```

If `sota_claim_allowed` is false, the model card must say so.

## Layout (Prot2Text-V2 style)

```
main.py                 # full pipeline
configs/phase1.yaml     # scenarios
pipeline/               # classes + stages
scripts/claim_gate.py   # SOTA sentence gate
pipeline/predict_v2.py  # LoRA adapter reload + inference snapshot
release/MODEL_CARD.md   # HF-style card (no false SOTA)
```

## Reproduce claim number (when gate passes)

```bash
source scripts/env.sh   # or project venv
python main.py --config configs/phase1.yaml --scenario full
python scripts/claim_gate.py full $OUTPUT_DIR \
  --seed-dir $SEED42 --seed-dir $SEED43 --seed-dir $SEED44 \
  --ablations-json $OUTPUT_DIR/ablations.json
```

## Reload persisted LoRA (Schmirler path)

```bash
python pipeline/predict_v2.py \
  --checkpoint /mnt/storage/.../phase1_sota_iter2_lora \
  --ns BPO \
  --fusion-json /mnt/storage/.../phase1_sota_iter1_fusion/winning_fusion.json
```

Adapters live at `<run>/<NS>/lora_adapter/` (peft `save_pretrained`).

## Cite dependencies honestly

- LoRA: Hu et al. / Microsoft LoRA (method dependency, not our novelty)
- InterLabelGO+: Liu et al. 2024 (named fusion substitute)
- HiGO-R2 knn_sharp: prior + bar (ported; see `pipeline/knn_sharp.py`)

## Data

See `research_workspace/design_notes/DATA_CONTRACT.md` — more than the two wanglab train/test sets.
