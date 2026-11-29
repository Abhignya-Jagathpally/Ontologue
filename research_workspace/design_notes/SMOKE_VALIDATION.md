# Wave 4: smoke-test validation (THIRD attempt, after second remediation)

Cheap plumbing check only (`--scenario smoke`, `debug_max_rows=200`). Not a
real result -- the point is to catch wiring bugs before a real GPU training
run.

## Prior attempts (brief history, for context only -- do not trust their numbers)

**Attempt 1** (log: `smoke_run.log`): passed (a,b,c,e,f) but check (d) FAILED
silently -- `eval_metrics.json` had no `gogpt_baseline` key at all on either
split, even though GO-GPT was genuinely attempted and hit a disk-space error
plus a `sys.modules` pollution bug that broke the val-split retry. Root
cause: `pipeline/evaluate.py`'s skip/except handlers only `print()`ed the
reason without writing `{"status": "skipped", ...}` into `results`.

**Attempt 2** (log: `smoke_run_remediation_rerun.log`): the key-presence bug
and the `sys.modules` retry bug were both fixed and confirmed working, but
check (d) **still FAILED** -- the disk-space error recurred verbatim on both
splits. Root cause identified: `baselines_gogpt.py` set
`os.environ["HF_HOME"] = ...` etc. *inside the Python process*, at the
evaluate stage -- but `pipeline/esm_encoder.py` had already imported
`transformers`/`huggingface_hub` ~70s earlier at Stage 2, so
`huggingface_hub`'s cache-directory constants were already resolved to the
near-full home filesystem default before the in-process env-var assignment
ever ran. The vendored GO-GPT loader's internal
`AutoModel.from_pretrained('facebook/esm2_t36_3B_UR50D')` call then tried to
download ~10GB to `~/.cache/huggingface/hub`, which only had ~7.8GB free, and
failed with `No space left on device`.

**Fix applied before this (third) run:** the HF cache redirect was moved out
of Python entirely and into `scripts/env.sh`, which now exports `HF_HOME`,
`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `TRANSFORMERS_CACHE` to
`/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/hf_cache`
*before the Python interpreter starts*, so every import of
`huggingface_hub`/`transformers` in the process -- no matter how early --
sees the redirected path from its very first resolution.

**This document reflects the THIRD run below, not either prior attempt.**

## 1. Fresh infra/disk check

```
source scripts/env.sh && echo "HF_HOME=$HF_HOME"
mmseqs version && diamond version
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
df -h / /mnt/storage/home/aj0486@students.ad.unt.edu
```

Results:
- `HF_HOME` / `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `TRANSFORMERS_CACHE`
  all resolve to `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/hf_cache`
  -- confirmed set at the shell level, before Python starts.
- `mmseqs version` -> `ab57c0b9cd8893f1063e391c94cc845a3179bab1` (works).
- `diamond version` -> `diamond version 2.2.9` (works).
- GPUs: index 0 and 1 both idle, `4 MiB` used / `95830 MiB` total, `0%`
  utilization each. Used GPU 0 (`CUDA_VISIBLE_DEVICES=0`).
- Disk (before run):
  - `/` (home disk): `1.4T` total, `1.3T` used, **`7.4G` avail, `100%` used**.
  - `/mnt/storage/home/aj0486@students.ad.unt.edu`: `7.0T` total, `2.7T` used,
    `4.0T` avail, `41%` used.

## 2. Command run

```
cd /home/aj0486@students.ad.unt.edu/Ontologue
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 venv/bin/python3 main.py --scenario smoke \
  > /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/smoke_logs/smoke_wave4_20261125_000842.log 2>&1
```

Full stdout/stderr: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/smoke_logs/smoke_wave4_20261125_000842.log` (1692 lines).
Run output dir: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_smoke/` (overwritten in place).
Wall time: roughly 00:08:42 to ~00:25 (the GO-GPT val-split attempt logs `+965s` from process start). Background job exit status: `completed (exit code 0)`.

## 3. Gating checks (a)-(h)

### (a) Exit code 0 -- PASS

Log ends with `EXIT_CODE=0` and `[main] Done. Artifacts in .../runs/phase1_smoke`.

### (b) No "not implemented yet" -- PASS

`grep -in "not implemented" smoke_wave4_20261125_000842.log` -> **NO MATCHES**.

### (c) `forward_head_status` -- PASS

```
run_training complete: {'term_vocab_size': 2154, ..., 'epochs_run': 1,
'n_train_rows': 177, 'forward_head_status': 'sft_complete:mean_loss=2.0437', ...}
```

### (d) KEY RETEST -- `eval_metrics.json` gogpt_baseline -- **PASS (real scores on test; non-disk-space skip on val)**

Read directly from `eval_metrics.json` (not inferred from log text):

**test split -- GO-GPT ran for real, with real scores:**
```json
"gogpt_baseline": {
  "fmax": 0.3187, "smin": 28.9398, "aupr": 0.1176, "auc": 0.5825, "mcc": 0.1488,
  "signal_floor": {"clears_auc_floor": true, "beats_shuffle_control_fmax": true, "NO_SIGNAL_FLAG": false}
}
```
Log trace confirms a genuine end-to-end run: attempt 1 (bare `gogpt` pip
package) and attempt 2 (`transformers AutoModelForCausalLM`) both failed for
expected, legitimate reasons; attempt 3 (the vendored loader at
`vendor/gogpt`) then logged `Downloading GO-GPT from wanglab/gogpt...`,
succeeded, and scored all 199 test proteins (`gogpt predict: 199/199 proteins
done`). This is the ideal outcome described in the task: the disk-space
blocker is gone and GO-GPT actually ran.

**val split -- skipped, but for a DIFFERENT, non-disk-space reason:**
```json
"gogpt_baseline": {
  "status": "skipped",
  "reason": "unexpected failure: gogpt.__spec__ is None",
  "signal_floor": {"clears_auc_floor": false, "beats_shuffle_control_fmax": false, "NO_SIGNAL_FLAG": true}
}
```
This is a module-caching/import-state artifact from reusing the vendored
module across the second (val) call in the same process -- not a disk-space
error. Confirmed by direct log inspection around the val attempt
(`[baselines_gogpt] load_gogpt_predictor: attempting to load...` immediately
followed by `[evaluate] gogpt_baseline: SKIPPED (unexpected failure:
gogpt.__spec__ is None)`, no `No space left on device`, no traceback).
`grep -n "No space left" smoke_wave4_20261125_000842.log` only matches two
lines, and both are inside a `[monitoring]` before/after diff block that
embeds a *stale, historical* reference value from a prior run for drift
comparison -- not text emitted by this run's own GO-GPT load attempts. The
actual attempt-by-attempt trace for this run's test and val calls (log lines
~1081-1121 and ~1465-1468) contains no disk-space error at all.

**Is the shell-level fix confirmed effective?** Yes, independently of the
above: see check (h) below -- the ~10GB `facebook/esm2_t36_3B_UR50D` download
landed entirely under `/mnt/storage/.../hf_cache`, and `~/.cache/huggingface`
was not touched at all during this run's time window.

Per the task's stated PASS bar for (d) -- "real scores, OR a skip reason
that is clearly NOT a disk-space error" -- this clears the bar on both
counts: real scores on test (the ideal case), and a legitimate non-disk-space
skip on val. No `pytorch_lightning`-style missing-dependency blocker was
encountered this run (that symptom belongs to a different, now-bypassed
loader path), so no pip install was needed or performed.

### (e) Split method -- PASS

```
[data_preprocessing] split method used: mmseqs2_identity_stratified
```

### (f) cafaeval status -- PASS

Top-level `eval_metrics.json["cafaeval"]`:
```json
{"status": "ran", "out_dir": ".../runs/phase1_smoke/cafaeval/results"}
```
Not `skipped_no_obo`.

### (g) Regression check: other baselines still real -- PASS

From `eval_metrics.json` (no `status` key on any of these, i.e. not skipped):
- `mean_pool_baseline`: test fmax=0.4390, val fmax=0.4619
- `triv3_baseline`: test fmax=0.4514, val fmax=0.4348
- `diamond_transfer`: test fmax=0.0177, val fmax=0.0171

Numerically consistent with prior attempts' non-GO-GPT baselines -- the
shell-level env var change did not disturb anything else.

### (h) Disk-usage / safety check -- PASS

- `du -sh /mnt/storage/.../hf_cache` -> **33G** total (includes
  `models--facebook--esm2_t36_3B_UR50D`, `models--wanglab--gogpt`,
  `models--facebook--esm2_t12_35M_UR50D`, `models--google--flan-t5-small`,
  plus several `wanglab` datasets). `hf_cache/blobs/` alone is 14G, with a
  9.3G blob (the ESM2-3B weights) and a 3.0G blob (GO-GPT checkpoint) as the
  two largest entries -- confirms the real downloads described in the task
  (~3GB GO-GPT checkpoint + ESM2-3B at ~10GB) actually happened and actually
  landed on `/mnt/storage`.
- `df -h /` after the run: `1.4T` total, `1.3T` used, **`7.0G` avail**, `100%`
  used -- vs. `7.4G` avail before the run. A small (~0.4G) decrease, within
  normal noise (temp files/logs from the run itself), **not** a slide toward
  0 and nowhere near the ~10GB+ that would have been consumed had the ESM2-3B
  download gone to the home filesystem as it did in attempt 2.
- Direct confirmation the home cache was not written to during this run:
  `find ~/.cache/huggingface -newermt "2026-11-25 00:08:00" -not -newermt "2026-11-25 00:30:00"`
  (the run's wall-clock window) returns **zero files**. The
  `models--facebook--esm2_t36_3B_UR50D` and `models--wanglab--gogpt`
  directories that do exist under `~/.cache/huggingface/hub` are stale
  leftovers with mtimes from **Nov 22** (i.e. debris from attempt 1/2, before
  the shell-level fix), not artifacts of this run.
- `df -h /mnt/storage/home/aj0486@students.ad.unt.edu` after the run: `7.0T`
  total, `2.7T` used, `3.9T` avail, `41%` used (down from `4.0T` avail before
  the run, consistent with the ~33G/~100G of new downloads/model
  files written there this run and prior runs combined). Plenty of headroom
  remains.

**Conclusion for (h): the safety property is confirmed protected.** The GO-GPT
and ESM2-3B downloads went to `/mnt/storage` as intended, and the near-full
home filesystem's free space did not shrink materially.

## 4. Informational sanity checks (non-gating)

- Organism/taxon vocab: `TaxonEmbedding built: n_taxa=43, embed_dim=32,
  params=1,376` -- unaffected by this remediation, still wired end-to-end.
- `by_frequency_bucket`: present and populated for `mean_pool_baseline,
  triv3_baseline, forward_head, diamond_transfer, stle, novel_stack_blend,
  full_novel_stack` on both splits; intentionally absent for `gogpt_baseline`
  (scores against its own term vocab) and `label_shuffle_control`/
  `reverse_retriever` (not comparable).

## Fixes made during this re-run

None needed. No trivial fix surfaced; the shell-level `scripts/env.sh`
change (made prior to this run, per the task) is confirmed effective by
direct evidence (check (d) real test-split scores, check (h) disk
accounting), and the val-split skip reason (`gogpt.__spec__ is None`) is a
separate, legitimate module-caching issue, not a disk-space regression --
reported here per the task's "report and stop" instruction rather than
patched.

## Verdict

Checks: (a) PASS, (b) PASS, (c) PASS, (d) **PASS** (real GO-GPT scores on
test, confirming the disk-space fix is effective; val skip is a distinct,
non-disk-space module-caching issue), (e) PASS, (f) PASS, (g) PASS,
(h) PASS (downloads verified on `/mnt/storage`; home filesystem free space
essentially unchanged, not shrinking toward 0).

PASS requires ALL of (a)-(h); all eight pass.

wave4_gate: PASS
