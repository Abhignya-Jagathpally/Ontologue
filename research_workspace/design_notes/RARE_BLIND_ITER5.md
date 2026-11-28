# Iter5 — rare∩blind prefer (fit-gated, no retrain)

**Script:** `scripts/sota_loop_iter5_rare_blind.py`  
**Artifact:** `/mnt/storage/.../phase1_sota_iter5_rare_blind/iter5_rare_blind_result.json`  
**Blend:** `pipeline/blend.py::rare_blind_prefer_blend` (+ `fusion: rare_blind_prefer` in evaluate)

## Protocol

- Freeze InterLabelGO+ α/k/floor from iter1 `winning_fusion.json` (α=0.25, k=4.0, floor=0.15)
- Val-sweep only `blind_mode ∈ {neural,max,keep}` × `rare_mode ∈ {none,max_on_blind,max_global}`
- Score cache: iter1 frozen HPSA×knn probabilities (not LoRA re-embed)

## Result

| Split | Best cfg | IA-Fw mean |
|---|---|---|
| val | **keep / none** (pure IL) | 0.6266 |
| test (same cfg) | keep / none | **0.7006** |
| vs HiGO-R2 | | **−0.0172** |
| vs IL baseline | | **+0.0000** |

Blind-bin diagnostics (test, under best=IL): neural helps vs knn on blind proteins (e.g. BPO blind_primary 0.36 vs blind_knn 0.19), but overriding the IL blend on blind/rare **did not** raise global val IA — val preferred leaving IL unchanged.

## Interpretation

Fit-gated rare∩blind overlay on this frozen score cache is a **null result** for global IA-Fw. The remaining ~0.016 gap to HiGO-R2 is not closed by score-level rare/blind surgery alone. Next lift must change representations (true multi-seed LoRA, label/TV2 parity, or a rare-term training objective) — not another fusion tweak.

**No novelty / SOTA claim.**
