# Wave 5 sign-off: `phase1_full_lora` production run

- run: `phase1_full_lora`, log `full_run_logs/full_lora_run_20261125_011431_v2.log`
- launched 2026-11-25 01:14:31, finished 2026-11-25 ~15:54 (`[main] Done.`) — ~14h40m wall clock, no crash of the overall process.
- artifacts: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_lora/`

## What actually ran clean

- Stages 1-7 (data/leakage-repaired split, LoRA encoder, joint-LoRA mean-pool training, STLE training, real ForwardHead SFT, RAFT) all completed with real, non-placeholder results — confirming the `LORA_OOM_FIX.md` fix holds on the full dataset, not just `lora_debug` scale.
  - `train_result.json`: joint-LoRA `trainable_param_count=14,504,550`, STLE `trainable_param_count=4,235,623`, `forward_head_status="sft_complete:mean_loss=0.4068"`.
  - `raft_result.json`: real reward-filtering run (8,000 sampled candidates -> 500 kept, pre-filter mean reward 0.344 -> post-filter 0.691, final SFT-on-filtered loss 0.165).
- cafaeval ran for real (`"cafaeval": {"status": "ran"}` in `eval_metrics.json`) — the GO-OBO hard gate is live, not `skipped_no_obo`.
- Common/mid/rare frequency-bucket stratification is present for every scored arm except `gogpt_baseline` (by design, documented reason: term-vocab misalignment) — hard gate #3 confirmed working end-to-end.
- **Mandatory baseline bar is met**: `forward_head` (fmax=0.5666) beats both `mean_pool_baseline` (0.3409 test / 0.3770 val) and `triv3_baseline` (0.3648 test / 0.3796 val) on Fmax, on both splits.
- `gogpt_baseline` scored for real on test (fmax=0.3005, and the only arm with `NO_SIGNAL_FLAG: false` / `clears_auc_floor: true`); skipped on val with the same `gogpt.__spec__ is None` module-caching artifact already documented as non-blocking in `SMOKE_VALIDATION.md`.

## What did NOT run clean — new finding, not previously documented

**`stle` evaluation OOM'd on both val and test**, which cascades into `novel_stack_blend` and `full_novel_stack` being skipped (`"need both diamond_transfer AND stle score matrices plus identity_bin_per_row -- never fabricating one side of the blend"`). This means **the project's actual novel-architecture deliverable — the DIAMOND/STLE hard blend — was never scored in this run.** Only `forward_head` (the instruction-tuned text-to-text decoder) got validated against the mandatory baselines.

Evidence from the log, test split (`full_run_logs/...v2.log:169717-169719`):
```
[esm_encoder] truncating 19/256 sequences in this batch to max_sequence_length=1022
[evaluate] stle: SKIPPED (failed: CUDA out of memory. Tried to allocate 54.20 GiB. GPU 0 has
a total capacity of 93.09 GiB of which 4.06 GiB is free. ... 84.52 GiB is allocated by PyTorch ...)
```
Same failure shape on val (line ~206974), different allocator fragmentation numbers but the same batch size and the same 54.20 GiB single-allocation request.

**Likely root cause (reported, not yet fixed or applied):** the batch size immediately preceding both crashes is **256** — `cfg["train"]["batch_size"]`, the same constant that caused the original Stage-4 OOM. `pipeline/train.py`'s STLE *training* path already learned this lesson and mini-batches at `lora_micro_batch_size=16` (confirmed in this run: 85,058 rows / 16 ≈ 5,317 batches/epoch, matching the log exactly). `pipeline/evaluate.py`'s STLE *scoring* path appears not to reuse that same micro-batch size — it's still driving `encoder.encode_residues` / the per-residue STLE head at `batch_size=256` over the full 27,750-term vocabulary, which is 16x the batch size the architecture was already shown to need shrinking for. I have not located or changed the exact line, per this project's own stated discipline of reporting rather than guessing a fix after a multi-hour run — this is a diagnosis from log evidence, not a verified line-level root cause yet.

**Secondary observation, not yet explained:** `diamond_transfer` scores essentially no signal on either split (fmax 0.0019 test / 0.0027 val, `beats_shuffle_control_fmax: false` on both — the only baseline arm that fails even that minimal floor). Its `fmax_source` is `"hand_rolled"` rather than `"cafaeval"`, unlike every other scored arm. This may be an expected characteristic of this split's homology coverage, or may itself be a bug in the DIAMOND transfer scoring path — not investigated further here since it's moot until STLE can be scored anyway (the blend needs both halves).

## Verdict

**Not a clean pass.** The mandatory-baseline bar (forward_head > mean_pool, triv3) is met and durable — that part of the remediation plan's verification bar is satisfied. But the actual novel-architecture claim this whole effort was built to validate is unscored due to a real, reproducible OOM in the evaluation path, distinct from the already-fixed training-path OOM. Wave 5 sign-off is **BLOCKED** on this specific issue.

## Recommended next step (for the user to decide, not applied)

Fix `pipeline/evaluate.py`'s STLE scoring path to batch at `train.lora_micro_batch_size` (or a dedicated, similarly small eval-time batch size) instead of `train.batch_size`, then re-run — ideally just Stage 8 (evaluate) if `main.py` supports resuming from cached Stage 1-7 artifacts, rather than another full ~15-hour run, since `train_result.json`/`raft_result.json` are already real and complete. This needs a human decision because (a) it's a second multi-hour-class GPU commitment on a shared machine, and (b) whether a stage-only re-run is actually supported needs to be checked before promising it.

## Steer update (2026-11-28) — Flatland / Spaceland

STLE eval micro-batch fix is now in `pipeline/evaluate.py`. Beyond that, the
scientific bar was steered (not just patched): see
`research_workspace/design_notes/FLATLAND_SPACELAND_STEER.md` and
`pipeline/flatland.py`. Next production eval must print a Spaceland VERDICT
and must refuse novelty claims if the DIAMOND plane is broken
(`frac_allzero_flatland_rows > 0.90`, consistent with this sign-off's
diamond Fmax≈0.002 finding).

**NEXT queued for running Claude session `fix-stle-eval-oom`:**  
`research_workspace/design_notes/NEXT_FOR_FIX_STLE_EVAL_OOM.md`  
(handoff pointer updated in `HANDOFF_CLAUDE_HIGO_R2.md`).
