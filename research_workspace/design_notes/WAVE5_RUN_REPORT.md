# Wave 5 — Production Full-LoRA Run Report

Status: **CRASHED (CUDA OutOfMemoryError) during Stage 4/11, before training began.**
No `train_result.json` or `eval_metrics.json` was produced. This report documents
the pre-flight snapshot, launch, timeline, full crash traceback, and root-cause
analysis, per the Wave 5 task instructions (report rather than guess a fix for a
nontrivial bug on a multi-hour run).

---

## 1. Pre-flight snapshot (fresh, this wave)

Captured at run start, 2026-11-25 ~00:32 CST.

**Toolchain** (after `source scripts/env.sh`):
```
[env] venv active: /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/venv/bin/python
[env] mmseqs: /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/mmseqs/bin/mmseqs
mmseqs version: ab57c0b9cd8893f1063e391c94cc845a3179bab1
diamond version 2.2.9
```

**GPUs** (both idle, no other user activity detected):
```
index, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, 4 MiB, 95830 MiB, 0 %
1, 4 MiB, 95830 MiB, 0 %
```
GPU 0 selected (tied with GPU 1; arbitrary pick between two equally-idle GPUs).
Each GPU has ~93 GiB usable (95830 MiB total).

**Disk**:
```
Filesystem                         Size  Used Avail Use% Mounted on
/dev/mapper/ubuntu--vg-ubuntu--lv  1.4T  1.3T  6.9G 100% /      <- home fs, tight (6.9G free) but not critical
/dev/mapper/storage-storage        7.0T  2.7T  3.9T 41% /mnt/storage  <- all heavy I/O (venv, data, hf_cache, outputs) lives here
```
`/` stayed at 6.9G free / 100% use for the entire session (unchanged before and
after the run) — nothing wrote to the wrong place this time; the near-full `/`
is a pre-existing steady-state condition, not something this run worsened.

HF cache pre-check: `/mnt/storage/.../ontologue_phase1/hf_cache` = 33G already
populated (confirms GO-GPT / other HF weights were cached from the smoke-test
wave, consistent with the task's expectation that no multi-GB re-download
would be needed).

---

## 2. Launch

Command actually executed (after sourcing `scripts/env.sh` in the same shell):
```
CUDA_VISIBLE_DEVICES=0 nohup venv/bin/python3 main.py --scenario full_lora \
  > /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/full_run_logs/full_lora_run_20261125_003229.log 2>&1 &
```

- **Log file:** `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/full_run_logs/full_lora_run_20261125_003229.log`
- **PID (actual `venv/bin/python3 main.py` process):** `119312` (parent shell wrapper PID 119307)
- **GPU:** 0 (via `CUDA_VISIBLE_DEVICES=0`)
- Output dir per `configs/phase1.yaml`'s `full_lora` scenario: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full_lora`

Note: the first launch attempt had a shell-quoting mistake (variable assignment
and `nohup` ended up inside the same backgrounded command group as a later
`echo`/`tail`, so the monitoring commands ran before `$LOGFILE` was visible in
the foreground shell). This was a **monitoring/shell-scripting artifact only**
— verified via `ps -ef` and the log file's actual contents that the real
`main.py` process (PID 119312) launched correctly, immediately, with the
correct GPU and log redirection. It did not affect the run itself.

---

## 3. Timeline

All times from the log file, elapsed from process start (00:32:29 CST):

| Elapsed | Event |
|---|---|
| +0s | Stage 1/11: config loaded, scenario `full_lora` merged over `configs/phase1.yaml` base. mmseqs2/diamond gate passed (found mmseqs2 at the expected path; hard-fails outside `smoke` scenario if missing — did not trigger). |
| +0s | Stage 2/11: seed=42 set, device=cuda. |
| +1s | Stage 3/11 begins: load train split `wanglab/gogpt-training-data` → 120,143 rows. |
| +2s | Load test split `wanglab/bioreason-pro-test-data` → 8,630 rows. Load extra train source `wanglab/bioreason-pro-sft-reasoning-data` → 117,002 rows; concatenated train = 237,145 rows. |
| ~+40s | Data preprocessing: dedup removed 114,431 train / 102 test exact-duplicate sequences → train=122,714, test=8,528. 0 rows dropped for malformed fields. mmseqs2 homology-stratified split begins (real mmseqs2 clustering, not random fallback — confirms the production split path, not the smoke-test shortcut). |
| ~+40s–236s | mmseqs2 clustering: 122,714 train sequences → 52,172 clusters → 5,217 clusters assigned to val. Homology-aware carve-out: train=110,485, val=12,229. Homology leak repair ran 7 rounds (ported from Ontologue-PK), progressively purging mixed clusters: round-by-round train_rows_dropped 24,021 → 1,290 → 96 → 11 → 8 → 1 → 0 (clean). Total: 3,030 mixed clusters purged, 25,427 train rows removed for leakage safety. **Final split: train=85,058, val=12,229, test=8,528.** Identity-bin counts: test {ge80: 8289, no_hit: 239}; val {ge80: 10155, no_hit: 2074} (no lt30/30_50/50_80 bins populated — all homologous pairs fell into the ge80/no_hit bins for this dataset, an honest property of the data, not a bug). |
| +236s (00:36:26) | `external_evidence` disabled (not configured) — correctly skipped, not silently absent. Stage: data_balance — computed label frequency over 85,058 train rows; 27,750 distinct GO terms; class-balanced weights (cb_beta=0.999) written to `class_weights.npz` + `data_balance_report.json` under the run's output_dir. |
| +239s (00:36:29) | Stage 4/11 begins: build ESM2 encoder (`facebook/esm2_t12_35M_UR50D`, hidden_dim=480, max_sequence_length=1022). Checkpoint loaded cleanly from cache (no re-download) with the expected/documented pooler.dense.* missing / lm_head.* unexpected key mismatch (encoder-only use case, explicitly noted as safe). **LoRA applied**: `target_modules=['query','value'] r=8 lora_alpha=8`, `trainable_params=184320`, `total_params=33684721` (0.5472% trainable) — confirms real LoRA wiring into the encoder. |
| +243s (00:36:33) | Feature extraction begins: "train split: skipping embedding cache because encoder.peft is active (gradients must reach the encoder)" — i.e. the keep_grad=True path for the LoRA run. batch_size=256 over 85,058 train rows (~333 batches). First batch: "truncating 21/256 sequences in this batch to max_sequence_length=1022". |
| **~+244s (00:36:34)** | **CRASH: `torch.OutOfMemoryError: CUDA out of memory`**, inside the very first feature-extraction batch's forward pass (never even printed "batch 1/333" — i.e. died mid-way through processing the first 256-sequence batch, not after accumulating many batches). Process exited; GPU memory returned to idle (4 MiB) immediately after. |

Total wall-clock before crash: **~4 minutes 5 seconds** (00:32:29 → ~00:36:34).

No GPU memory was observably occupied by any other user's process at any point
checked (GPU 0 and GPU 1 both read 4 MiB / 0% util before launch and again
immediately after the crash) — this was not resource contention from another
user; it is a genuine OOM caused by this run's own request.

---

## 4. Full crash traceback

```
[feature_extraction 00:36:33] extracting mean-pool features, batch_size=256, cache_dir=.../ontologue_phase1/cache
[feature_extraction] train split: skipping embedding cache because encoder.peft is active (gradients must reach the encoder)
[feature_extraction] train: 85058 rows, batching at size 256
[esm_encoder] truncating 21/256 sequences in this batch to max_sequence_length=1022
Traceback (most recent call last):
  File ".../main.py", line 253, in <module>
    raise SystemExit(main())
  File ".../main.py", line 145, in main
    features = extract_features(encoder, splits, cfg) if splits is not None else None
  File ".../pipeline/feature_extraction.py", line 67, in extract_features
    features[split_name] = _extract_split(...)
  File ".../pipeline/feature_extraction.py", line 172, in _extract_split
    batch_embeddings = encoder.mean_pool(sequences)  # (batch, hidden_dim), grad-attached
  File ".../pipeline/esm_encoder.py", line 235, in mean_pool
    hidden_states, attention_mask = self._forward(sequences, force_grad=grad_enabled)
  File ".../pipeline/esm_encoder.py", line 217, in _forward
    outputs = self.model(**encoded)
  ... (peft_model.py -> transformers esm modeling, standard forward stack) ...
  File ".../transformers/models/esm/modeling_esm.py", line 440, in forward
    hidden_states = gelu(hidden_states)
  File ".../transformers/models/esm/modeling_esm.py", line 85, in gelu
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.87 GiB.
GPU 0 has a total capacity of 93.09 GiB of which 1.65 GiB is free.
Including non-PyTorch memory, this process has 91.43 GiB memory in use.
Of the allocated memory 90.19 GiB is allocated by PyTorch, and 594.59 MiB is
reserved by PyTorch but unallocated.
```

Process exit: non-zero (unhandled `torch.OutOfMemoryError` propagated out of
`main()`, re-raised as `SystemExit`). No Python traceback truncation — this is
the complete, final traceback written to the log.

---

## 5. Root-cause analysis (reported, not fixed — nontrivial per task constraints)

This is **not** a transient/contention OOM (both GPUs were confirmed idle
immediately before launch and immediately after the crash) and **not** a
trivial off-by-one/import bug. It is a real memory-sizing bug in the
LoRA/joint-training feature-extraction path:

- `pipeline/feature_extraction.py`'s `_extract_split()` has two modes, gated
  by `keep_grad` (set from whether `encoder.peft` is active — i.e. true for
  every `full_lora`-scenario train-split extraction):
  - `keep_grad=False` (frozen path): each batch runs under `torch.no_grad()`
    and is `.detach().cpu()`'d immediately — no autograd graph retained.
  - `keep_grad=True` (LoRA path, used here): each batch's `encoder.mean_pool(sequences)`
    call is left **fully grad-attached on GPU**, intentionally, "so gradients
    reach the LoRA-adapted encoder weights" for the later ForwardHead SFT
    stage (per the function's own docstring, lines 138-152).
  - The crash happened inside the **very first** batch of 256 sequences
    (never printed the "batch 1/333" progress line that follows a
    successful batch), so this is not a slow accumulation across ~333
    batches — a single batch already exhausted the 93 GiB GPU.
  - Root cause: `train.batch_size: 256` (configs/phase1.yaml, shared by both
    frozen and LoRA paths) combined with `encoder.max_sequence_length=1022`
    and `keep_grad=True` makes a single forward pass through all 12 ESM2
    transformer layers retain every layer's self-attention score matrix and
    activations for eventual backward. Self-attention memory scales with
    `batch * heads * seq_len^2 * layers` — at batch=256, seq_len up to 1022,
    across 12 layers, this is drastically larger with gradients retained
    than the equivalent `no_grad()` frozen-path forward, which is the path
    that was actually validated at 85k-row scale in earlier waves (the
    frozen `full` scenario's prior log `runs/phase1_full.log` exists from an
    earlier wave and did not hit this, consistent with it using the
    `no_grad` branch).
  - The smoke-test scenario never exercises this failure mode because
    `debug_max_rows=200` caps the data small enough (and/or batch counts low
    enough) that even a single oversized batch's footprint happened to fit,
    or smoke's much smaller row count meant fewer/smaller batches were
    tried — it did not surface the per-batch sizing problem at all.

**Why this needs a human/architectural decision, not a guessed one-line fix:**
a correct fix requires choosing among several nontrivial, consequential
options — e.g. (a) a separate, much smaller `batch_size` specifically for the
`keep_grad=True` extraction path, (b) switching this stage to mixed precision
(fp16/bf16) and/or gradient checkpointing to cut attention-memory footprint,
(c) restructuring so the encoder forward pass happens *inside* the per-batch
training loop (interleaved with immediate backward + graph release) instead
of precomputing grad-attached features for the entire 85,058-row split
upfront, or (d) some combination. Each has different correctness/performance
implications for the rest of the pipeline (ForwardHead SFT, RAFT, evaluation)
that go beyond what should be guessed mid-run on a multi-hour production job.
Per the task's explicit constraint, this is reported rather than patched.

---

## 6. Post-crash state verification

- `ps -ef` / `pgrep -af main.py`: **no `main.py` process running** — confirmed
  clean exit (crashed, not hung).
- GPU 0 and GPU 1 both back to **4 MiB used / 0% util** — no leaked GPU memory,
  no other user's job affected.
- `/` free space: **unchanged at 6.9G free** before and after — this run did
  not write anything to the wrong place or worsen the shared disk's near-full
  condition.
- `/mnt/storage` free space: **unchanged at 3.9T free (41% used)**.
- Output dir `/mnt/storage/.../runs/phase1_full_lora/` contains only the two
  artifacts written *before* the crash: `data_balance_report.json`,
  `class_weights.npz`. **No `train_result.json`. No `eval_metrics.json`.**
  Training (Stage 5+) never began — the crash occurred in Stage 4/11
  (feature extraction), before model-building/training/RAFT/evaluation.

---

## 7. Metrics table

**Not available.** The run crashed before Stage 5/11 (model build/training)
and never reached evaluation. No arm (`mean_pool_baseline`, `triv3_baseline`,
`forward_head`, `diamond_transfer`, `stle`, `novel_stack_blend`/`full_novel_stack`,
`gogpt_baseline`) has any real or honest-skip result to report on either split,
because `eval_metrics.json` does not exist.

---

## 8. Recommendation

Do not re-launch `full_lora` as-is — it will deterministically OOM again at
the same point (this is a sizing bug, not noise). Before any retry, a human
or a dedicated code-fix pass should decide and implement one of the mitigation
options in Section 5 (most likely: a smaller batch size for the
`keep_grad=True` extraction path, combined with mixed precision), then
re-validate with a smoke-scale run before re-attempting the full production
run.

---

wave5_gate: FAIL
