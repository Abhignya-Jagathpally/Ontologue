# V2 diagnosis: why the Wave-5 `phase1_full_lora` run has no usable result

Investigated 2026-11-25 against `runs/phase1_full_lora/` (eval_metrics.json,
cafaeval_real/*, the 207k-line run log) and the code on `master`. The STLE
OOM reported in `WAVE5_SIGNOFF.md` is real, but it is the least important of
seven independent defects. Every learned arm in that run is at chance level;
the "forward_head beats baselines" sign-off does not hold.

## Evidence that nothing learned carries per-protein signal

| arm (test) | macro AUC | macro AUPR | reading |
|---|---|---|---|
| mean_pool_baseline | 0.503 (val 0.458) | 0.0053 | chance |
| forward_head | 0.5001 | 0.0036 | chance |
| triv3 (constant) | 0.500 | 0.0035 | chance by construction |
| diamond_transfer | 0.500 | 0.0035 | all-zero matrix |
| GO-GPT | 0.587 | 0.075 | the only arm with signal |

AUPR approximately equal to label prevalence is the signature of a model
whose scores are independent of the protein.

## Defects, in order of impact

1. **Inverted class-balanced loss (root cause of "no signal").**
   `data_balance.py` stores the Cui et al. weight `(1-b)/(1-b^n)` under the
   key `effective_num`; that weight is <= 1 for every term (about 0.001 for
   frequent terms, 1.0 for singletons). `train.py::_build_loss` passes it as
   `BCEWithLogitsLoss(pos_weight=...)`, so positives are down-weighted up to
   1000x relative to negatives. The minimiser is "predict nothing": joint-LoRA
   loss falls to 1e-4 inside epoch 1 (log line ~13400), i.e. all logits pushed
   to -inf.
2. **Mean-pool baseline scored with a different encoder than it was trained
   on.** Joint-LoRA trains the baseline on online LoRA-encoder embeddings;
   `evaluate.py::_score_mean_pool` scores it on `split["embeddings"]`, the
   static pre-LoRA embeddings from Stage 4. Furthermore the same LoRA encoder
   is trained again by the STLE loop after the baseline was checkpointed, so
   even online re-encoding would not reproduce the training encoder.
3. **LoRA encoder weights are never saved.** Only `mean_pool_baseline.pt` and
   `sparse_term_local_head.pt` are checkpointed. An evaluation-only re-run of
   STLE is therefore impossible from the existing artifacts; the encoder state
   STLE was trained against is lost.
4. **ForwardHead mode collapse.** In `cafaeval_real/test/forward_head/preds`
   4,568 of 8,528 proteins receive the identical 14-term set (cytoplasm /
   nucleus / protein binding + ancestors); the rest get a handful of other
   templates. flan-t5-small reads the amino-acid string as subword text,
   which carries little usable signal at this scale.
5. **Fmax = max over namespaces.** `cafaeval_io.parse_fmax_ia` keeps the
   largest `f` across all rows of `evaluation_all.tsv`, which mixes BPO, CCO
   and MFO. The headline 0.5666 is ForwardHead's CCO Fmax; its BPO Fmax is
   0.0045 and MFO 0.320. Literature reports Fmax per namespace.
6. **DIAMOND transfer is an all-zero matrix.** The datasets' key is
   `protein_id`; every module calls `row.get("id")`, which is always None, so
   each falls back to its own synthetic id (`test{i}` in data_preprocessing,
   `test_{i}` in feature_extraction, a re-enumerated `train{i}` over the final
   train rows in evaluate). The log confirms "8528/8528 rows had no best hit".
   On a test set where 97% of proteins have a >=80%-identity train hit, this
   hid what is likely the strongest baseline.
7. **STLE eval OOM.** `SparseTermLocalHead.forward` materialises
   `scores = (batch, n_terms, seq_len)`: 256 x 27,750 x 1,024 x 4 B = 27 GiB per
   copy, and `masked_fill` allocates a second copy (the 54.20 GiB request).
   Shrinking the batch only moves the wall; memory is O(B*T*L) in training too.

## Data facts that change the experimental design

- `bioreason-pro-sft-reasoning-data` (124,367 ids) is a strict subset of
  `gogpt-training-data` (133,492 ids): `extra_train_sources` only duplicated rows.
- Test (8,630): 760 ids and 1,380 exact sequences also occur in train, yet
  copying the exact match's train labels only reaches protein-centric F=0.386
  (about 9.7 new terms per protein). It is a temporal "new annotations" benchmark.
- Labels are already true-path propagated (roots present). Test namespace
  coverage: BP 67%, MF 24%, CC 40%.
- Test sequences are long (median 585, p90 1,899); 1,022-token truncation
  discards a large fraction of residues. Windowed encoding is required.
- The IA table written by `cafaeval_io.write_ia_table` uses `-log2 P(t)`, not
  the standard `-log2 P(t | parents(t))` (Clark & Radivojac 2013), so its
  "IA-weighted" numbers would not be comparable to published values.

## Consequence

The run cannot be rescued by re-running Stage 8. The v2 branch (`ontologue-v2`)
rebuilds the data/ID layer, caches frozen ESM2 embeddings once (so every head,
seed and ablation trains in minutes instead of hours), scores the homology
baseline correctly, evaluates per namespace with correct IA, and replaces STLE
with a design whose memory does not scale with the full term vocabulary.
