# LoRA Stage-4 CUDA OOM: root cause + fix

## The crash being fixed

`python main.py --scenario full_lora` on the real ~85,058-row training split
(`encoder.peft` set, `train.batch_size=256` inherited from the top-level
default, `encoder.max_sequence_length=1022`) crashed in **Stage 4 (feature
extraction)** within the first few minutes with:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.87 GiB.
GPU 0 has a total capacity of 93.09 GiB ... this process has 91.43 GiB memory in use.
```

Both H100 NVL GPUs were confirmed idle before/after -- a genuine sizing/
architecture bug, not contention. `full` (frozen encoder) never hit this
because its Stage-4 path is `torch.no_grad()`; `smoke` masked it because it
overrides `train.batch_size` down to 8, too small to ever expose the real
memory footprint.

## Root cause: **(c) -- both, but (b) is the dominant, structural flaw**

### (b) Eager, grad-attached, whole-split accumulation (the deep flaw)

`pipeline/feature_extraction.py`'s `extract_features()` special-cased the
TRAIN split whenever `encoder.peft_cfg` was truthy: it called
`_extract_split(..., keep_grad=True)`, which looped over the **entire
85,058-row split** in sub-batches of `cfg["train"]["batch_size"]` (256),
calling `encoder.mean_pool(sequences)` **without** `torch.no_grad()` and
**without** `.detach()`, appending every batch's still-grad-attached output
to a Python list (`embedding_batches`), and only at the very end doing
`torch.cat(embedding_batches, dim=0)`.

Because `.backward()` is never called during extraction (that only happens
later, in Stage 6 training), **every previously-processed batch's autograd
graph stayed retained in GPU memory simultaneously, for the whole split**.
Memory grows monotonically with the number of batches processed, independent
of how small any single batch's own forward pass is -- this is architecturally
unsound regardless of per-batch size. With ~332 batches at batch_size=256
over 85,058 rows, the run accumulated to ~91.4GB before the allocator failed
on the next 1.87GB request -- exactly matching the observed error.

It was also **entirely pointless**: `pipeline/feature_selection.py`'s
`select_features()` immediately calls `.detach().cpu().numpy()` on whatever
`extract_features` returns for `"embeddings"` before fitting PCA (severing
any graph anyway), and `pipeline/train.py`'s joint-LoRA path
(`_train_joint_lora_mean_pool` / `_train_sparse_term_local_head`) **never
consumed `features["train"]["embeddings"]` in the first place** -- both
already re-tokenize and re-run the encoder themselves, fresh, per training
mini-batch (`encoder.mean_pool(batch_sequences, grad_enabled=True)` /
`encoder.encode_residues(batch_sequences)`), immediately following each
mini-batch with `loss.backward()` + `optimizer.step()`. So the entire eager
grad-attached extraction computed a tensor that nothing downstream ever used
for gradients.

### (a) Sub-batch size compounding it

Each of those retained sub-batch graphs was itself not small:
`cfg["train"]["batch_size"]=256` sequences up to `max_sequence_length=1022`
through 12 ESM2 layers, un-detached. Back-of-envelope for ESM2-t12-35M
(hidden=480, 12 layers, 20 heads, intermediate_size=1920), fp32, naive
(non-flash) attention-matrix accounting, at the full 1022-token cap:
attention probs `20 heads * 1022^2 * 4 bytes * 12 layers ~= 0.94 GB/sequence`
+ FFN activations `1022 * 1920 * 4 bytes * 12 layers ~= 0.09 GB/sequence`
=> **~1 GB of retained forward-activation memory per sequence** at the cap.
A batch of 256 such sequences is therefore on the order of hundreds of GB on
its own in the worst case (most real sequences are shorter than 1022, which
is why the real run accumulated gradually across ~332 batches rather than
blowing up on batch 1) -- but even setting aside the cross-batch
accumulation in (b), reusing the 256-sized linear-probe batch size for a
grad-attached encoder forward pass was never going to be safe at this
sequence length.

**Verdict: (c).** (b) is the structural defect that makes the crash
inevitable regardless of batch size (and makes the whole computation
wasted effort); (a) determines how quickly (b) exhausts memory and how
large each individual OOM spike can be.

## The fix

### 1. `pipeline/feature_extraction.py`

Removed the `keep_grad=True` code path entirely. Every split -- including
TRAIN under LoRA -- now goes through the exact same cheap
`torch.no_grad()` + `.detach()` + on-disk-cache path
(`_extract_split_cached`) that the frozen `full` scenario already runs
safely at the same `batch_size`/`max_sequence_length`. This is correct
because `peft`'s LoRA `B` matrix is zero-initialized, so a no-grad forward
through a freshly-built (not-yet-trained) LoRA adapter is numerically
identical to the frozen base encoder, and this extraction only ever runs
before any training step has touched the adapter weights.

- `extract_features()` (was: special-cased TRAIN+peft branch calling
  `_extract_split(..., keep_grad=True)`; now: all three splits call
  `_extract_split_cached` identically, no peft special-case at all).
- `_extract_split()` (was: `keep_grad: bool = False` parameter with an
  `if keep_grad: ... else: with torch.no_grad(): ...` branch; now: always
  `with torch.no_grad(): ... .detach().cpu()`, parameter removed).

Net effect: Stage 4 for `full_lora` now has the **identical** memory profile
as Stage 4 for `full` (proven safe in production). No micro-batching was
even needed here, since the no-grad path never retains a graph across
batches in the first place.

### 2. `pipeline/train.py`

**a. New `lora_micro_batch_size`.** `_train_joint_lora_mean_pool` and
`_train_sparse_term_local_head` both ran a real gradient-enabled ESM2
forward pass per mini-batch and previously batched at
`cfg["train"]["batch_size"]` (256, tuned for the cheap frozen-embedding
linear probe). Changed both to:

```python
batch_size = int(train_cfg.get("lora_micro_batch_size", DEFAULT_LORA_MICRO_BATCH_SIZE))
```

(was `batch_size = int(train_cfg["batch_size"])` in both functions).
`DEFAULT_LORA_MICRO_BATCH_SIZE = 16`, defined at module top with the
back-of-envelope memory estimate from the root-cause section above (~1GB
retained activation per worst-case sequence => ~16GB for a 16-sequence
mini-batch at the 1022-token cap, comfortably inside a 93GB H100 with large
headroom, not at the edge). Added `train.lora_micro_batch_size: 16` to
`configs/phase1.yaml`'s top-level `train:` block (sensible default, used
by `full_lora` and every future peft scenario automatically; `full_lora`'s
and `smoke`'s own scenario blocks were not otherwise touched).

**b. Fixed a shape-mismatch bug uncovered once the OOM no longer masked it.**
`run_training()` originally built `MeanPoolBaseline` at
`hidden_dim = int(embeddings.shape[-1])`, i.e. `features["train"]["embeddings"]`'s
width *after* `feature_selection.py`'s static PCA (e.g. 480 -> ~67-127
components). But the joint-LoRA path's online `encoder.mean_pool(...,
grad_enabled=True)` returns the encoder's **raw, un-PCA'd** hidden_dim
(480) every mini-batch -- PCA is fit only on the eagerly-extracted
`features["train"]["embeddings"]` tensor, which the joint-LoRA path never
consumes. Before this fix, the very first real joint-LoRA training batch
would have crashed with `RuntimeError: mat1 and mat2 shapes cannot be
multiplied` (confirmed live below) -- previously unreachable because the
OOM in Stage 4 always crashed first.

Fix: computed `encoder`/`sequences`/`use_joint_lora` once near the top of
`run_training` (previously computed twice, further down, as two separately
drifting copies of the same condition) and branched `hidden_dim`:

```python
if use_joint_lora:
    hidden_dim = int(encoder.hidden_dim)      # raw encoder width -- matches the
                                               # online per-batch mean_pool() output
else:
    hidden_dim = int(embeddings.shape[-1])    # unchanged: PCA-reduced width
    ...                                        # (existing declared_hidden_dim check, untouched)
```

The two later `if encoder is not None and getattr(encoder, "peft_cfg", None)
and sequences:` gates (step 4's mean_pool_baseline branch and step 4b's STLE
branch) now just read `if use_joint_lora:`, reusing the single
already-computed flag instead of re-deriving it.

`SparseTermLocalHead`'s hidden_dim (`stle_hidden_dim`, built from
`encoder.hidden_dim` directly) was **already correct** before this session
(a prior fix, per its own docstring) -- it never had this bug, so no change
was needed there beyond the micro-batch size.

### 3. `configs/phase1.yaml`

- Added `train.lora_micro_batch_size: 16` to the top-level `train:` block
  (see 2a above).
- Added a new nested `scenarios.lora_debug` scenario: `debug_max_rows: 500`
  (bigger than `smoke`'s 200, so several full `lora_micro_batch_size`
  mini-batches actually run per epoch) + the same `encoder.peft` block as
  `full_lora`, deliberately **not** overriding `train.lora_micro_batch_size`
  or `encoder.max_sequence_length`, so it exercises the real production
  per-batch memory footprint at a small row count -- unlike `smoke`, which
  also overrides `train.batch_size` down to 8 and therefore never exercised
  the real memory blowup that caused this bug.

## Validation

1. `venv/bin/python3 -m py_compile pipeline/*.py main.py` -> clean, no errors.

2. Ran the new scenario for real, GPU 0 confirmed idle (`nvidia-smi`: 4MiB
   used on both GPUs) immediately before:

   ```
   source scripts/env.sh && CUDA_VISIBLE_DEVICES=0 venv/bin/python3 main.py --scenario lora_debug
   ```

   Log: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/full_run_logs/lora_debug.log`
   Artifacts: `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_lora_debug/`

### Result: Stage 4/5/6 -- the scope of this fix -- all passed clean

```
[Ontologue] === Stage 4/11: Build ESM2 encoder + extract/select features ===
...  (no OOM; train/val/test all go through the same no-grad cached path)

[Ontologue] === Stage 6/11: Train ===
[train] use_joint_lora=True: building MeanPoolBaseline at encoder.hidden_dim=480 (raw) --
  NOT the PCA-reduced features['train']['embeddings'].shape[-1]=95, which joint-LoRA
  training never consumes
[train] run_training: 437 training rows, hidden_dim=480, use_joint_lora=True
[train] _train_joint_lora_mean_pool: n=437, lora_micro_batch_size=16
  (NOT train.batch_size -- see this function's docstring), epochs=1, encoder_lr=0.0001,
  mean_pool_lr=0.0001, vocab_size=3543, taxon_ids=provided
[train] _train_joint_lora_mean_pool: trainable_param_count=2,004,439
  (encoder LoRA params + mean_pool_baseline)
[train] [joint-lora] epoch 1/1 batch 7/28 loss=0.6796
[train] [joint-lora] epoch 1/1 batch 14/28 loss=0.6669
[train] [joint-lora] epoch 1/1 batch 21/28 loss=0.6541
[train] [joint-lora] epoch 1/1 batch 28/28 loss=0.6429
[train] [joint-lora] epoch 1/1 mean loss=0.6653
[train] _train_sparse_term_local_head: trainable_param_count=1,112,920
  (encoder LoRA params + SparseTermLocalHead)
[train] [stle] epoch 1/1 batch 7/28 loss=0.6809
[train] [stle] epoch 1/1 batch 14/28 loss=0.6712
[train] [stle] epoch 1/1 batch 21/28 loss=0.6657
[train] [stle] epoch 1/1 batch 28/28 loss=0.6578
[train] [stle] epoch 1/1 mean loss=0.6717
[train] run_training complete: {'term_vocab_size': 3543, 'mean_pool_baseline_final_loss':
  0.6653, 'joint_lora_training': {'status': 'joint_lora_complete', ...}, 'stle_training':
  {'status': 'stle_training_complete', ...}, ...}
```

- No CUDA OOM anywhere in Stage 4, 5, or 6.
- `trainable_param_count` nonzero for both joint-LoRA (2,004,439) and STLE
  (1,112,920).
- Loss printed every few batches and **decreases monotonically** within
  each epoch for both the joint-LoRA path (0.6796 -> 0.6429, mean 0.6653)
  and STLE (0.6809 -> 0.6578, mean 0.6717).
- `train_result.json` (`/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_lora_debug/train_result.json`)
  confirms both `"status": "joint_lora_complete"` and
  `"status": "stle_training_complete"`, and `mean_pool_baseline.pt` /
  `sparse_term_local_head.pt` checkpoints were written to that directory.

### GPU memory observed (nvidia-smi, GPU 0, polled every ~12s)

```
00:49:10  0, 4 MiB      (idle, before Stage 4)
00:49:23  0, 4 MiB      (still in Stage 3/early Stage 4)
00:49:35  0, 15515 MiB  (encoder + LoRA loaded, Stage 6 joint-LoRA running)
00:49:47  0, 15921 MiB  (STLE training running)
```

**Peak observed: ~15.9 GB**, against a 93.09 GiB ceiling -- roughly 83GB of
headroom, consistent with (and a bit under) the ~16GB back-of-envelope
estimate for `lora_micro_batch_size=16` at `max_sequence_length=1022`.
(Caveat: 12-second polling granularity could miss a brief sub-12s transient
spike above this value; a `torch.cuda.max_memory_allocated()` instrumentation
hook would give an exact figure but was not added, as it's outside this
fix's scope.)

## A separate, pre-existing issue surfaced -- NOT fixed here (out of scope)

The `lora_debug` run went on to crash in **Stage 8 (evaluate)**, after
Stages 4-7 all completed:

```
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (498x127 and 512x3543)
```

This is `pipeline/evaluate.py`'s `_score_mean_pool` feeding the TEST split's
*PCA-reduced* embeddings (127-wide, from `feature_selection.py`, unaffected
by this fix) into `mean_pool_baseline`, which this fix correctly now builds
at the encoder's *raw* width (480+32 taxon = 512) to match the joint-LoRA
training path. Val/test are never retrained, so they still go through the
PCA-reduced path -- a real, pre-existing inconsistency between
`feature_selection.py`'s PCA (uniformly applied to train/val/test) and the
joint-LoRA training path's raw-embedding convention, now exposed because
training itself no longer crashes first. Fixing it would mean touching
`pipeline/evaluate.py` (e.g. have the mean-pool scorer re-derive raw
`encoder.mean_pool()` embeddings for val/test at eval time when
`use_joint_lora` was active, mirroring training) or `pipeline/feature_selection.py`
(skip PCA uniformly whenever LoRA is active) -- both outside this task's
explicit allowed-file list (`feature_extraction.py`, `train.py`, `model.py`,
`configs/phase1.yaml`) and outside its stated validation bar (Stage 4/5
extraction + Stage 6 training with decreasing loss, both of which this
fix satisfies). Flagging as follow-up work, not fixed in this pass.

## Verdict

Stage 4 (feature extraction) no longer OOMs, LoRA + mean-pool-baseline
joint fine-tuning and SparseTermLocalHead training both ran for real with
nonzero trainable parameters and genuinely decreasing loss, and peak GPU
memory stayed at ~15.9GB against a 93GB ceiling -- comfortable headroom,
not an edge case. This is real, observed evidence from an actual run, not
reasoning alone.

lora_oom_fix: VERIFIED

## 2026-11-25 update: fixing the Stage 8 PCA/dimension-mismatch crash flagged above as follow-up

The "separate, pre-existing issue surfaced -- NOT fixed here" section above
flagged a real Stage 8 (evaluate) crash in the `lora_debug` run that this
fix's own validation left unaddressed:

```
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (498x127 and 512x3543)
```

### Root cause confirmed

`pipeline/feature_selection.py`'s `select_features()` unconditionally fit a
static PCA on train embeddings and applied the same fitted projection to
train/val/test alike, regardless of whether joint-LoRA is active. But
`pipeline/train.py`'s `run_training()` (this fix's own step 1b above) builds
`mean_pool_baseline` at `encoder.hidden_dim` (raw width, e.g. 480 + the
32-wide taxon embedding, concatenated internally in
`MeanPoolBaseline.__init__`) whenever `use_joint_lora` is true -- because the
joint-LoRA training loop re-runs the encoder fresh per mini-batch on raw
sequences, never consuming the PCA-reduced `features["train"]["embeddings"]`
tensor at all. `pipeline/evaluate.py`'s `_score_mean_pool`, by contrast,
scores val/test by feeding `split["embeddings"]` -- i.e. whatever
`feature_selection.py` produced -- directly into that same
`mean_pool_baseline`. With PCA always applied, val/test arrived at Stage 8
as ~127-wide vectors against a Linear layer built for 480+32=512, hence the
crash. `pipeline/model.py` needed no changes -- `MeanPoolBaseline` already
adds the taxon width internally (`nn.Linear(hidden_dim + taxon_dim,
vocab_size)`); only the raw `hidden_dim` it's called with mattered.

### The fix: `pipeline/feature_selection.py` only

Added a bypass branch at the top of `select_features()` (before any PCA
fitting), gated on the exact same condition `pipeline/train.py`'s
`run_training()` uses to decide `use_joint_lora` (`encoder is not None and
getattr(encoder, "peft_cfg", None) and sequences`), reconstructed from `cfg`
since this function is never given the encoder object itself:

```python
# pipeline/feature_selection.py:84-85 (new)
train_sequences = features["train"].get("sequences")
use_joint_lora = bool(cfg.get("encoder", {}).get("peft")) and bool(train_sequences)
```

This is an exact proxy for `encoder.peft_cfg`: `pipeline/esm_encoder.py`'s
`ESMEncoder.__init__` sets `self.peft_cfg = encoder_cfg.get("peft")` directly
from `cfg["encoder"]["peft"]`, and `main.py` always builds the encoder before
calling `select_features()` in Stage 4, so `encoder` is never `None` at this
call site.

When `use_joint_lora` is true (`pipeline/feature_selection.py:87-116`, new),
`select_features()` now returns early, **before** any `PCA(...)`/`.fit(...)`
call: `hidden_dim` stays at the encoder's raw width, and every split's
`"embeddings"` tensor is passed through completely unchanged (same object,
not even a copy), with `"selection_method": "none_joint_lora_bypass"`,
`"n_components": hidden_dim`, and `"explained_variance_ratio": None`. No
`pca.joblib` is written in this mode (confirmed absent from the validation
run's artifact directory below). When `use_joint_lora` is false (`full`,
`smoke`), execution falls through to the original, completely unmodified PCA
fit-on-train/apply-to-all-splits code (`pipeline/feature_selection.py:118-190`)
-- this is a conditional bypass, not a removal of PCA for everyone.

Why bypass rather than some other dimension-matching trick: PCA fit on a
frozen pretrained embedding space doesn't make sense once the encoder itself
is being fine-tuned -- the embedding space shifts every epoch as the LoRA
adapters train, so a PCA basis fit once, before training even starts, on the
not-yet-trained encoder's embeddings is stale from the first gradient step
onward. "PCA-then-train" is only a coherent pipeline when the encoder is
frozen and its embeddings are static for the whole run -- true for
`full`/`smoke`, never true for `full_lora`/`lora_debug`. Skipping PCA for
joint-LoRA isn't just a dimension-matching hack to dodge the Stage 8 crash;
it's the conceptually correct choice for this training mode.

### Validation

1. `venv/bin/python3 -m py_compile pipeline/*.py main.py` -> clean, no errors.

2. Re-ran `lora_debug` twice, end-to-end, through Stage 11 (not just
   Stage 4/5/6 as this fix's original validation did):

   **Run A (unmodified scenario, GPU 0, both GPUs confirmed idle via
   `nvidia-smi` beforehand):**
   `source scripts/env.sh && CUDA_VISIBLE_DEVICES=0 venv/bin/python3 main.py --scenario lora_debug`
   (log: `/tmp/.../lora_debug_fullrun.log`, artifacts:
   `.../runs/phase1_lora_debug/`). Confirmed live in this run:
   - `[feature_selection] joint-LoRA active ... -- BYPASSING PCA entirely ...
     (hidden_dim=480) on train/val/test alike`, followed by
     `train: ... shape (437, 480)`, `val: ... shape (50, 480)`,
     `test: ... shape (498, 480)` -- all three splits at the encoder's raw
     width, none PCA-reduced.
   - `[train] use_joint_lora=True: building MeanPoolBaseline at
     encoder.hidden_dim=480 (raw)` -- matches.
   - Training completed: `joint_lora_training.status=joint_lora_complete`
     (`trainable_param_count=2,004,439`, loss 0.6796->0.6429, mean 0.6653) and
     `stle_training.status=stle_training_complete`
     (`trainable_param_count=1,112,920`, loss 0.6809->0.6578, mean 0.6717) --
     identical to this fix's original Stage 6 validation above, i.e. no
     regression.
   - **Stage 8 test split, the exact crash site:** `[evaluate]
     mean_pool_baseline: scored -> matrix shape (498, 3543)` with real
     `Fmax=0.0304`, `Smin=19.3153`, `AUPR`/`AUC`/`MCC` all computed (1295/3543
     terms scored) -- no `RuntimeError: addmm: mat1 and mat2 shapes cannot be
     multiplied`, the crash this fix targets, confirmed gone.
   - GPU memory (`nvidia-smi`, GPU 0) during Stage 6 training:
     **~12GB**, consistent with this fix's original ~15.9GB observation (no
     new blowup from this change).
   - This run went on to hit the GO-GPT baseline (`eval.baselines` includes
     `gogpt` by default), which loads its own ESM2-t36-3B encoder and runs
     unbatched per-sequence beam-search generation over all 498+50
     sequences -- extremely slow (tens of minutes+) but **entirely
     unrelated** to this fix (pre-existing `pipeline/baselines_gogpt.py`
     behavior, no dimension logic touched here) and pushed GPU 0 to ~47GB
     (still well under the 93GB ceiling, no OOM). Left running in the
     background rather than killed; not needed for this fix's validation
     once Run B (below) completed the full pipeline faster.

   **Run B (confirmatory, GPU 1, idle beforehand): same `lora_debug`
   scenario**, with two `--override` flags to make the real-time validation
   tractable without changing any file or touching the dimension-fix code
   path: `eval.baselines=[mean_pool, triv3]` (drops only the slow, unrelated
   GO-GPT baseline from the comparison table -- GUARDRAILS.md's two
   *mandatory* baselines, mean-pool and TRIV-3, both still run) and
   `train.output_dir=.../runs/phase1_lora_debug_pcafix_check` (separate
   directory so it cannot race with Run A's still-running process on the
   same files):

   ```
   CUDA_VISIBLE_DEVICES=1 venv/bin/python3 main.py --scenario lora_debug \
     --override "eval.baselines=[mean_pool, triv3]" \
     --override "train.output_dir=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_lora_debug_pcafix_check"
   ```

   This run reached `[main] Done. Artifacts in
   .../runs/phase1_lora_debug_pcafix_check` -- **all 11 stages, for real,
   including Stage 9 (clustering/UMAP), Stage 10 (visualize/report,
   `metrics_comparison_{test,val}.png` + `RUN_SUMMARY.md` written), and
   Stage 11 (monitoring log row appended)**. `train_result.json` shows the
   same `joint_lora_complete`/`stle_training_complete` statuses and losses as
   Run A (0.6653266272374562 / 0.6717174883399691) plus
   `forward_head_status: "sft_complete:mean_loss=1.8319"`. No `pca.joblib`
   file exists anywhere in this run's output directory, confirming PCA truly
   never ran.

   **`eval_metrics.json` (written to
   `.../runs/phase1_lora_debug_pcafix_check/eval_metrics.json`), the exact
   file this task asked to confirm, `mean_pool_baseline` scores, both
   splits, real (non-error) numbers:**

   | split | fmax | smin | aupr | auc | mcc |
   |---|---|---|---|---|---|
   | val (n=50) | 0.3644 | 39.2032 | 0.1016 | 0.4728 | -0.0020 |
   | test (n=498) | 0.3339 | 19.3153 | 0.0289 | 0.4976 | -0.0000 |

   (These are cafaeval's own CLI-computed, propagated scores as written to
   JSON; the quick in-script print during the run reports a different,
   non-propagated Fmax approximation -- e.g. `Fmax: 0.0304` for test in the
   live log -- both come from the same successfully-scored (498, 3543) /
   (50, 3543) matrices, just two different scoring conventions, and neither
   is an error placeholder.) Both scores are real, non-degenerate numbers
   produced by actually running cafaeval's CLI against real prediction/
   ground-truth files -- not a crash, not a skip, not a placeholder.

3. GPU memory, Run B (GPU 1): ~12-16GB range during Stage 6 training
   (consistent with Run A and this fix's original validation); later stages
   (Stage 8's STLE/forward-head scoring, which calls
   `encoder.encode_residues()` at `cfg["train"]["batch_size"]=256` --
   `pipeline/evaluate.py` code, untouched by this fix or the original
   LoRA-OOM fix, which only changed the *training* loop's batching) pushed
   GPU 1 up to ~47GB. Comfortably under the 93GB/95GB ceiling in both runs,
   no OOM -- but flagging this as a separate, pre-existing, not-this-fix's-
   scope observation: `pipeline/evaluate.py`'s own encoder-forward batching
   for STLE/forward-head scoring was never micro-batched the way
   `pipeline/train.py`'s training loop was in this fix's original pass. Not
   fixed here (out of scope -- no crash observed, just worth a future look).

### Verdict

The Stage 8 PCA/dimension-mismatch crash flagged as follow-up work in this
fix's original validation is fixed: `pipeline/feature_selection.py` now
bypasses PCA entirely for the joint-LoRA case, train/val/test all stay at
the encoder's raw hidden_dim, and `mean_pool_baseline` built at that same
raw width scores all three splits without a shape mismatch. Verified via
two real, independent, full end-to-end `lora_debug` runs (one unmodified
through the crash site and Stage 6, one all the way through Stage 11 with
only the unrelated, slow GO-GPT baseline excluded via config override) --
real `eval_metrics.json` output with non-degenerate `mean_pool_baseline`
scores on both val and test, real `train_result.json` showing unchanged
(non-regressed) training losses and trainable-parameter counts, and no new
GPU memory blowup. Not reasoning alone.

pca_dim_fix: VERIFIED
