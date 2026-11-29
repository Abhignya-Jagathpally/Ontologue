# Spaceland Eval Report (Wave 5 close)

**Repo:** `~/Ontologue` master only. Ontologue-v2 untouched.  
**Directive:** `NEXT_FOR_FIX_STLE_EVAL_OOM.md` — Stage-8 / eval-only re-score; fix DIAMOND plane if broken; no novelty unless VERDICT says so.

---

## Run path / log

| Item | Absolute path |
|---|---|
| Checkpoint (trained Wave 5) | `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_lora/` |
| Eval-only out dir | `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_lora_spaceland_eval/` |
| Metrics JSON | `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_lora_spaceland_eval/eval_metrics.json` |
| Full log | `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/logs/phase1_full_lora_spaceland_eval.log` |
| Preflight DIAMOND JSON | `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/_spaceland_preflight/diamond_plane.json` |
| Preflight note | `.../phase1_full_lora_spaceland_eval/PREFLIGHT_NOTE.txt` |

**Path used:** `scripts/eval_only.py` (Stage-8-only; no `main.py` resume).  
**Override:** `eval.baselines=[mean_pool,triv3]` — drops optional multi-hour GoGPT baseline only; STLE / DIAMOND / Flatland / Spaceland unchanged.  
**Honest caveat (script banner):** LoRA adapters were never persisted; encoder rebuilt here is zero-init LoRA (= frozen ESM2 base) feeding the loaded STLE head. `stle` / blend neural numbers are a real lower bound, not a reproduction of the original end-to-end-trained STLE. `diamond_transfer` is unaffected.

---

## Required log observations (confirmed)

- `[evaluate] stle: scoring n=8528 with lora_micro_batch_size=16` — **no** 54 GiB OOM (also `n=12229` on val).
- `[flatland] state ...` lines at transforms (y_true, diamond, residuals, blind/strong subsets).
- `[flatland] VERDICT arm=... spaceland_positive_candidate=...` for `stle` and `novel_stack_blend` on **test and val**.
- `novel_stack_blend` and `spaceland_prefer_blend` rows present in comparison tables and `eval_metrics.json`.

---

## DIAMOND Flatland plane

Preflight (before GPU eval):

- test `frac_allzero_rows=0.0974` (threshold for “broken” was `>0.90`)
- `mean_terms_fired=35.31`
- hits resolvable in train: `7697/7697`

Post-fix ID alignment in `data_preprocessing.py` already landed; plane is **not broken**. No further wiring fix required this turn.

| Split | DIAMOND Fmax | `frac_allzero_rows` |
|---|---|---|
| test | **0.2879** | 0.0974 |
| val | **0.3754** | 0.1769 |

---

## Scorecard

| Arm | test Fmax | val Fmax |
|---|---|---|
| STLE scored? | **yes** — 0.0019 | 0.0028 |
| DIAMOND | 0.2879 | 0.3754 |
| `novel_stack_blend` | 0.2796 | 0.3856 |
| `spaceland_prefer_blend` | 0.2808 | 0.3619 |
| mean_pool_baseline (cafaeval Fmax) | 0.3409 | 0.3770 |

`novel_stack_blend` frequency buckets (test): common 0.2820 / mid 0.0685 / rare 0.0308.

---

## Spaceland VERDICT (paste)

**test / stle:**
```
[flatland] VERDICT arm='stle': spaceland_positive_candidate=False (residual_blind_fmax=0.002402356954846054 vs flatland_blind_fmax=0.16400664577593133, low_echo=True, rare_blind_residual_fmax=7.138270178800517e-05, flatland_plane_broken=False frac_zero_rows=0.0974)
[flatland] Still Flatland (or unscored): neural arm has not demonstrated homology-orthogonal height on blind strata. Do NOT write a novelty claim.
```

**test / novel_stack_blend:**
```
[flatland] VERDICT arm='novel_stack_blend': spaceland_positive_candidate=False (residual_blind_fmax=0.0032389575611078644 vs flatland_blind_fmax=0.16400664577593133, low_echo=False, rare_blind_residual_fmax=0.00011727162140281352, flatland_plane_broken=False frac_zero_rows=0.0974)
[flatland] Still Flatland (or unscored): neural arm has not demonstrated homology-orthogonal height on blind strata. Do NOT write a novelty claim.
```

**val / stle:**
```
[flatland] VERDICT arm='stle': spaceland_positive_candidate=False (residual_blind_fmax=0.0020805798087414175 vs flatland_blind_fmax=0.17701150511275263, low_echo=True, rare_blind_residual_fmax=0.00010838206422609174, flatland_plane_broken=False frac_zero_rows=0.1769)
```

**val / novel_stack_blend:**
```
[flatland] VERDICT arm='novel_stack_blend': spaceland_positive_candidate=False (residual_blind_fmax=0.0020805798087414175 vs flatland_blind_fmax=0.17701150511275263, low_echo=False, rare_blind_residual_fmax=3.9279593167069277e-05, flatland_plane_broken=False frac_zero_rows=0.1769)
```

---

## Rare ∩ blind residual Fmax

| Split / arm | `rare_blind_residual_fmax` |
|---|---|
| test / stle | **7.14e-05** |
| test / novel_stack_blend | **1.17e-04** |
| val / stle | **1.08e-04** |
| val / novel_stack_blend | **3.93e-05** |

(Not skipped — computed on Flatland-blind proteins ∩ rare-term columns.)

---

## Claim allowed?

**No novelty claim.**

`spaceland_positive_candidate=False` for every scored neural arm on test and val. Flatland plane is healthy (`flatland_plane_broken=False`), so the negative is a real Spaceland miss under this eval-only lower-bound STLE — not a null-plane artifact. Overall Fmax of blend/DIAMOND is **not** grounds for a revolutionary / SOTA claim.

---

## Done criteria checklist

- [x] `SPACELAND_EVAL_REPORT.md` exists  
- [x] STLE no longer OOM-skips (`lora_micro_batch_size=16`)  
- [x] Flatland VERDICT printed for ≥1 neural arm (`stle`, `novel_stack_blend`)  
- [x] DIAMOND plane diagnosed and confirmed fixed (not broken)  
