# NEXT for Claude session `fix-stle-eval-oom`

**Repo:** `~/Ontologue` (master only). Do **not** edit `~/Ontologue-v2`.  
**Read first:** `research_workspace/design_notes/FLATLAND_SPACELAND_STEER.md` and `WAVE5_SIGNOFF.md`.  
**Already done (do not re-do):** STLE eval micro-batch fix in `pipeline/evaluate.py` (`lora_micro_batch_size`); Flatland/Spaceland module + wiring in `pipeline/flatland.py`, `evaluate.py`, `main.py`.

---

## Goal of this next turn

Close Wave 5 by **scoring** the novel stack under the new Spaceland triangulation — not by inventing another architecture.

## Ordered instructions (follow exactly)

### 1. Preflight (no GPU burn yet)

1. Confirm working tree is `~/Ontologue`.
2. `source scripts/env.sh` (or the project venv under `/mnt/storage/.../ontologue_phase1/venv`).
3. Verify these exist and import clean:
   - `pipeline/flatland.py`
   - STLE path in `pipeline/evaluate.py` uses `lora_micro_batch_size` (not `train.batch_size`)
4. Inventory cached Wave 5 artifacts:
   - `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_lora/`
   - Need at least: trained checkpoints (`sparse_term_local_head.pt`, encoder/LoRA, forward_head), `train_result.json`, split/feature caches if any.
5. Check whether **eval-only / stage-resume** is supported. If yes, use it. If not, document that fact in one short note and use the smallest safe path that still reaches Stage 8 with real STLE+DIAMOND (prefer smoke/`lora_debug` only to validate wiring; full eval if artifacts allow).

### 2. Fix Flatland plane if broken (blocking)

Wave 5 saw `diamond_transfer` Fmax ≈ 0.002. Before trusting any Spaceland VERDICT:

1. Print quantified DIAMOND state: `frac_allzero_rows`, mean terms fired, hit coverage.
2. If `frac_allzero_flatland_rows > 0.90` (or Fmax still near zero while `ge80` dominates identity bins), **diagnose `best_hit_train_id` ↔ `protein_ids` alignment** in `pipeline/retrieval_baselines.py` / evaluate’s `eval_rows` construction. Fix the wiring; do not claim neural novelty against a null plane.
3. Re-score DIAMOND only until it is a real Flatland baseline (or an honest, documented homology-coverage limit — not a silent ID mismatch).

### 3. Run evaluate with Flatland prints

1. Launch the eval (eval-only if possible) writing to a **new** output dir under `/mnt/storage/.../ontologue_phase1/runs/` (home disk is full — never dump multi-GB there).
2. In the log, you **must** observe:
   - `[evaluate] stle: scoring ... lora_micro_batch_size=16` (or configured micro-batch) — **no** 54 GiB OOM
   - `[flatland] state ...` lines at transforms
   - `[flatland] VERDICT arm=... spaceland_positive_candidate=...`
   - `novel_stack_blend` **and** `spaceland_prefer_blend` rows (or honest skips with reasons)
3. If STLE OOMs again: shrink micro-batch further (e.g. 8→4), keep residue tensors off GPU after each chunk (`empty_cache` already present), report the working size. Do not silently skip the blend.

### 4. Report (honest, short)

Write `research_workspace/design_notes/SPACELAND_EVAL_REPORT.md` with:

| Item | Required content |
|---|---|
| Run path / log | absolute paths |
| STLE scored? | yes/no + Fmax val/test |
| DIAMOND scored? | Fmax + `frac_allzero_rows` |
| `novel_stack_blend` | Fmax + by identity / frequency if present |
| `spaceland_prefer_blend` | Fmax |
| Spaceland VERDICT | paste the VERDICT line per neural arm |
| Rare∩blind residual Fmax | number or honest skip |
| Claim allowed? | **only** if `spaceland_positive_candidate=True` **and** Flatland plane not broken; else explicitly “no novelty claim” |

### 5. Hard rules

- Do **not** fabricate a blend side if STLE or DIAMOND is missing.
- Do **not** write a revolutionary / SOTA claim from overall Fmax alone.
- Do **not** touch Ontologue-v2 / HiGO-R2 restore work.
- Do **not** start a new architecture; this turn is measure + fix plane + score.
- Prefer report-over-guess if a multi-hour GPU decision is needed — ask the user before another full 15h train.

## Done when

`SPACELAND_EVAL_REPORT.md` exists, STLE no longer OOM-skips on the chosen run scale, and the Flatland VERDICT is printed for at least one neural arm (or DIAMOND plane-break is diagnosed and fixed/documented).
