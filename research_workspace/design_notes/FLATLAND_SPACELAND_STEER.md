# Flatland → Spaceland steer (Abbott-inspired)

Steers Phase I past the four shortcomings identified after Wave 5:

1. Novel stack unscored (STLE eval OOM) → eval path now micro-batches at `lora_micro_batch_size` and prints quantified residue-tensor state before scoring.
2. Novelty mostly inherited → **new falsifiable claim**, not a re-tune of STLE: homology-orthogonal *height*.
3. Homology ceiling ignored → triangulation is *against* DIAMOND on Flatland-blind strata, not a bulk Fmax race.
4. goal.md wider than the loop → this steer narrows the revolutionary bar to one measurable quadrant: **rare GO ∩ Flatland-blind proteins**.

## Abbott mapping

| Flatland concept | Pipeline object |
|---|---|
| Lineland (1D) | TRIV / frequency prior |
| Flatland (2D plane) | Sequence-homology / DIAMOND transfer |
| Spaceland (height) | Residual `clip(neural − flatland, 0)` |
| Sphere’s expanding circle | Neural Fmax that looks good overall but is a Flatland echo |
| “What you cannot see, you must not claim” | `print_quantified_state` at every transform |

## What landed

- `pipeline/flatland.py`
  - `print_quantified_state` — shape / mean / std / min / max / sparsity / finite_frac / row-L2
  - `spaceland_residual` — homology-orthogonal height
  - `triangulate_spaceland` — blind / strong / rare∩blind gates + top-k Jaccard redundancy + printed VERDICT
  - `spaceland_prefer_blend` — non-learned Spaceland-first blend (neural on `{no_hit, lt30}`, DIAMOND on strong bins, max elsewhere). Reported **beside** Ontologue-PK `hard_identity_bin_blend`, never as a replacement (GUARDRAILS: no learned gate).
- `pipeline/evaluate.py` — STLE micro-batch + cache clear; Spaceland triangulation after blend; y_true quantified before scorers.
- `main.py` — quantified states after clean/split, extract, select, model build, and train numeric leaves.

## Falsifiable gate (do not soften)

A run may call an arm **Spaceland-positive candidate** only if:

- `residual_on_blind.fmax > flatland_on_blind.fmax`, and
- top-k Jaccard redundancy vs DIAMOND has `mean_jaccard < 0.5`.

Even then: multi-seed + Holm (GUARDRAILS) before any written novelty claim. Rare∩blind residual Fmax is the load-bearing number for “revolutionary,” not overall test Fmax.

## Why this is not re-litigating failed ideas

- Not a learned blend / MoE novelty gate (failed in Ontologue-PK).
- Not structure/MD/contact channels (failed in PFA).
- Not “STLE wins overall Fmax” (near-misses evaporated under tighter stats).
- It is a **measurement discipline**: credit only height Flatland cannot see.

## Next run recommendation

**Queued for session `fix-stle-eval-oom`:** follow  
`research_workspace/design_notes/NEXT_FOR_FIX_STLE_EVAL_OOM.md` (also linked from `HANDOFF_CLAUDE_HIGO_R2.md`).

Prefer Stage-8-only re-eval on cached `phase1_full_lora` artifacts if `main.py` resume is available; otherwise a smoke `full_lora` path that reaches evaluate. Confirm in the log:

- `[evaluate] stle: scoring ... lora_micro_batch_size=16`
- `[flatland] VERDICT ... spaceland_positive_candidate=...`
- `spaceland_prefer_blend` and `novel_stack_blend` both present in `eval_metrics.json`

If DIAMOND remains near-zero Fmax, Flatland itself is broken (hit-id alignment) — Spaceland triangulation will print `frac_allzero_rows` high and must be fixed before any neural novelty claim.
