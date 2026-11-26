# Wave 3 Independent Verification (Code-Finishing)

Prepared by: Wave 3 verifier, independently re-checking the five parallel
Wave 3 agents' code-finishing edits against the Wave 1 sign-off
(`research_workspace/PHASE1_SIGNOFF.md`). All claims below were checked
directly against the current working-tree code, not taken from the five
agents' own reports.

---

## 1. Compile / test results

- `venv/bin/python3 -m py_compile pipeline/*.py main.py` -- **CLEAN**, no
  errors, across every file in `pipeline/` and `main.py` (not just the files
  each lane individually touched).
- `venv/bin/python3 -m ast.parse` sanity pass on the specific cross-lane
  files (`train.py`, `evaluate.py`, `model.py`, `alignment.py`,
  `feature_extraction.py`, `feature_selection.py`, `main.py`) -- **OK**.
- `venv/bin/python3 -m pytest tests/ -v` -- **8/8 PASSED**:
  `test_blend.py` (3), `test_config.py` (3), `test_data_balance.py` (2).

---

## 2. Per-lane spot-check results

**Lane 1 (config/env):**
- `configs/phase1.yaml:58` -- confirmed `baselines: [mean_pool, triv3,
  gogpt]`. Confirmed none of the three scenario blocks (`smoke`, `full`,
  `full_lora`) override the top-level `eval` key, so this applies to every
  real-run scenario. **CONFIRMED CORRECT.**
- `scripts/env.sh` -- diff shows a new line
  `export PATH="$STORE/bin/diamond:$PATH"` added after the existing mmseqs
  PATH line. Confirmed the target binary actually exists and is executable
  at `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/diamond/diamond`
  (32MB, `-rwxrwxr-x`), and mmseqs likewise exists at
  `.../bin/mmseqs/bin/mmseqs`. **CONFIRMED CORRECT** -- both tools are
  genuinely resolvable via `shutil.which` once `env.sh` is sourced, not just
  referenced in a comment.

**Lane 2 (feature pipeline):**
- `pipeline/feature_selection.py:46` -- `train_np =
  train_embeddings.detach().cpu().numpy()`. **CONFIRMED.**
- `pipeline/feature_selection.py:94` -- `reduced_np =
  pca.transform(split["embeddings"].detach().cpu().numpy())`.
  **CONFIRMED.**
- `organisms` threading: `pipeline/feature_extraction.py`'s `_extract_split`
  (fresh-compute path, used both directly and via `_extract_split_cached`'s
  no-cache/compute-fresh branches) unconditionally returns an `"organisms"`
  key built from `row.get("organism")`. `_extract_split_cached`'s
  cache-hit branch has an explicit backward-compat patch
  (`if "organisms" not in cached: cached["organisms"] = [row.get("organism")
  for row in rows]`), mirroring the existing `"sequences"` backward-compat
  block. Every code path through `extract_features` therefore guarantees an
  `"organisms"` key is present on the returned split dict.
  `pipeline/feature_selection.py:107` does a direct (non-`.get`) passthrough
  `"organisms": split["organisms"]`, which is safe given the guarantee above.
  **CONFIRMED CORRECT** end-to-end, including the stale-cache
  backward-compat case.

**Lane 3 (model/train):**
- `pipeline/model.py`'s `MeanPoolBaseline.__init__` builds
  `self.linear = nn.Linear(hidden_dim + taxon_dim, vocab_size)` where
  `taxon_dim = taxon_embedding.embed_dim if taxon_embedding is not None else
  0`, and `forward()` concatenates `taxon_features` onto
  `pooled_embeddings` via `torch.cat([...], dim=-1)` **before** calling
  `self.linear(...)`. Confirmed concatenation happens before the final
  linear layer, not after and not discarded. When `taxon_embedding` is set
  but no `taxon_ids` are passed, it defaults every row to
  `TaxonEmbedding.UNKNOWN_TAXON_ID` rather than crashing -- this is the
  mechanism that keeps `pipeline/evaluate.py`'s single-arg call
  (`baseline(embeddings.to(device))`, no `taxon_ids`) working safely.
  **CONFIRMED CORRECT.**
- `pipeline/train.py`'s `_build_organism_vocab` (line 52) is called at line
  643 to build a real organism vocabulary from
  `features['train']['organisms']`, with an honest fallback to the
  `n_taxa=1` unknown-only placeholder if the field is missing. `TaxonEmbedding`
  is rebuilt with the real `n_taxa` (line 669) and passed into the rebuilt
  `MeanPoolBaseline` (line 679-681) for the static-embeddings path.
  The joint-LoRA path (`_train_joint_lora_mean_pool`, called at line 742-745)
  also receives `organism_to_idx` and per-row `"organism"` fields inside
  `train_rows`. **CONFIRMED applied to both paths.**
- `_fit_reverse_retriever` (line 440) now takes a `sequences` parameter and,
  when `sequences` is truthy, fits on real
  `{"sequence": seq, "go_ids": ids}` records built from the actual
  amino-acid strings, not protein IDs. The call site at line 791
  (`_fit_reverse_retriever(model["reverse_retriever"], protein_ids,
  sequences, go_ids_list)`) passes the real `sequences` variable (defined at
  line 731 as `train_split.get("sequences")`), which is the same variable
  already used by the joint-LoRA/STLE gates above it in the same function.
  **CONFIRMED CORRECT** -- note a stale inline comment directly above the
  call site (line 790: "Fit reverse_retriever (reduced info: protein_id
  stands in for raw sequence, see above)") was NOT updated and now
  contradicts the code immediately below it; this is a harmless doc/comment
  staleness issue, not a functional bug (see "New issues" section).
- Flagged follow-up (`pipeline/inference.py`'s `load_mean_pool_head`):
  independently confirmed real. `load_mean_pool_head` (line 153) builds
  `MeanPoolBaseline(hidden_dim=hidden_dim, vocab_size=vocab_size)` with no
  `taxon_embedding` argument, then calls `head.load_state_dict(state_dict)`
  with default `strict=True`. Any checkpoint trained after this wave's
  taxon-embedding wiring will carry `taxon_embedding.embedding.weight` keys
  and a `linear.weight` shape that includes the taxon dim, which this
  strict load does not handle. Confirmed `pipeline/inference.py` is never
  imported by `main.py` or any other `pipeline/*.py` module (grep across
  the whole tree found zero import references) -- it is a standalone CLI
  tool, off the Wave 5 GPU run path. **Non-blocking, as claimed.**

**Lane 4 (evaluate/alignment):**
- `pipeline/evaluate.py` adds `compute_term_frequency_buckets` (line 329)
  and `score_by_frequency_bucket` (line 395), and `run_evaluation` builds
  `term_freq_buckets` once (line 1075) and attaches
  `row["by_frequency_bucket"] = score_by_frequency_bucket(...)` to every
  model arm's result row: mean_pool (749), diamond (779), STLE (821), blend
  (840), full_stack (859). `gogpt_baseline` explicitly sets
  `results["gogpt_baseline"]["by_frequency_bucket"] = None` (899) with an
  inline comment explaining gogpt scores against its own vocabulary, not
  `term_vocab`'s bucket index space -- a legitimate, documented exclusion,
  not an oversight. **CONFIRMED wired correctly into every arm except the
  one legitimately excluded.**
- `pipeline/alignment.py`: `_check_generation_quality` (line 178) and the
  gate logic inside `run_alignment`'s `method == "raft"` branch (lines
  626-663) run the gate, compute `mean_f1`, and only call
  `raft_filter_and_retrain(...)` at line 663 -- strictly **after** the gate
  check at line 639 (`if mean_f1 <= GENERATION_QUALITY_THRESHOLD: ... return
  ...`) which returns early on failure without ever reaching
  `raft_filter_and_retrain`. **CONFIRMED the gate sits before, and can
  short-circuit, the RAFT call**, not after.
- `main.py` Stage 7 (lines 170-199) builds `val_rows` from
  `features['val']['sequences']`/`go_ids`, falling back to `None` when the
  val split lacks raw sequences (degrading honestly inside
  `run_alignment`, per that function's own docstring), and passes
  `val_rows=val_rows` into `run_alignment`. **CONFIRMED wired.**
- Flagged soft dependency (`real_cafaeval_ready` needing
  `split.get("protein_ids")` non-`None`): independently confirmed this is
  **already handled defensively**, not merely unverified risk --
  `pipeline/evaluate.py` lines 707-714 explicitly check
  `protein_ids = split.get("protein_ids")` and set
  `real_cafaeval_ready = False` with a printed reason if `protein_ids is
  None`, falling back to hand-rolled Fmax/Smin rather than crashing. This
  is a non-blocking, already-graceful code path, better than the lane's own
  report implied ("unverified" reads as more exposed than the code
  actually is).

**Lane 5 (tests/docs):**
- `tests/test_data_balance.py`, `tests/test_blend.py`, `tests/test_config.py`,
  `tests/__init__.py` all present; `pytest tests/ -v` independently confirms
  8/8 passing (see Section 1).
- `_class_weights`'s `ZeroDivisionError` risk
  (`effective_num[j] = (1 - cb_beta) / (1 - cb_beta ** count_j)` divides by
  zero when `count_j == 0`, since `cb_beta ** 0 == 1`): confirmed present
  in `pipeline/data_balance.py` at the cited line. Confirmed not reachable
  via the current real call path (`run_training`'s `term_vocab` is always
  built from `term_counts.keys()` via `_build_term_vocab`, so every term
  passed into `_class_weights` necessarily has `count_j >= 1`).
  **Non-blocking, as claimed** -- a latent landmine if a future caller ever
  passes a term vocabulary from a different source than
  `term_counts.keys()`, but not a bug on today's path.
- `research_workspace/design_notes/INFERENCE_USAGE.md` present.

---

## 3. Cross-file consistency check

- **`pipeline/train.py`'s `MeanPoolBaseline(...)` construction call
  (line 679-681) vs. `pipeline/model.py`'s updated
  `MeanPoolBaseline.__init__` signature** (`hidden_dim, vocab_size,
  taxon_embedding=None`): call passes `hidden_dim=hidden_dim,
  vocab_size=len(term_vocab), taxon_embedding=taxon_embedding` -- all three
  keyword names match the current signature exactly. **CONSISTENT.**
- **`pipeline/evaluate.py`'s call into `MeanPoolBaseline.forward`**
  (`_score_mean_pool`, line 478: `logits = baseline(embeddings.to(device))`)
  vs. the new `forward(self, pooled_embeddings, taxon_ids=None)` signature:
  single positional arg maps to `pooled_embeddings`; `taxon_ids` is omitted
  and defaults to `None`, which `forward()` handles by defaulting every row
  to `UNKNOWN_TAXON_ID` rather than raising. **CONSISTENT -- does not now
  require a taxon id at this call site.**
- **`main.py`'s calls into `extract_features` / `select_features` /
  `run_training` / `run_alignment` / `run_evaluation`**: all five call
  sites' positional/keyword arguments match the current function
  signatures in `feature_extraction.py`, `feature_selection.py`,
  `train.py`, `alignment.py`, `evaluate.py` respectively (checked by direct
  `def`-vs-call-site comparison; see raw greps in the verification
  transcript). **CONSISTENT.**
- **`_fit_reverse_retriever`'s new `sequences` parameter vs. its only call
  site** (line 791): call site's `sequences` variable is the same
  `train_split.get("sequences")` already in scope and used by the
  joint-LoRA gate a few lines above. **CONSISTENT.**

No cross-file signature mismatch was found between any two of the five
lanes' edits.

---

## 4. The four originally-named blunders -- current-code check

(a) **ESM2 fine-tuning is real (not frozen-only) under `full_lora`:**
`pipeline/esm_encoder.py`'s `EsmEncoder.__init__` reads `self.peft_cfg =
encoder_cfg.get("peft")` and calls `self._apply_lora(peft_cfg)` when set
(line 147-148); `_apply_lora` applies real LoRA to `target_modules` with
`r`/`lora_alpha`/`lora_dropout` from config. `encode`/`encode_residues` skip
`torch.no_grad()` whenever `self.peft_cfg` is set (`use_no_grad =
self.frozen and not self.peft_cfg and not force_grad`), so gradients flow.
`pipeline/train.py`'s `_train_joint_lora_mean_pool` and the STLE-training
branch both gate on `encoder.peft_cfg` truthy AND `sequences` present, and
build an optimizer over `[p for p in encoder.model.parameters() if
p.requires_grad]` (the LoRA params) jointly with the head. `configs/
phase1.yaml`'s `full_lora` scenario sets `encoder.peft.{target_modules,
r, lora_alpha}`. **CONFIRMED real, not frozen-only, for `full_lora`.**

(b) **GO-GPT baseline reachable:** `configs/phase1.yaml:58` includes
`gogpt` in `eval.baselines`, unoverridden by any scenario; `pipeline/
evaluate.py`'s gate (`"gogpt" in cfg["eval"]["baselines"]`) is therefore
true for every real scenario. **CONFIRMED reachable.**

(c) **mmseqs2/DIAMOND no longer silently fall back:** `main.py`'s
`_enforce_mmseqs_gate` (called unconditionally from `main()`) raises
`SystemExit(1)` outside the `smoke` scenario if neither `mmseqs` nor
`diamond` resolves via `shutil.which`. `scripts/env.sh` now puts both
real, executable binaries on `PATH`. **CONFIRMED the hard gate is live and
both tools are genuinely resolvable**, so no real run can silently
fall back to the leakage-blind random split.

(d) **ForwardHead fine-tuning not skipped:** `pipeline/train.py`'s
`run_training` reads `sequences = train_split.get("sequences")` (now
reliably populated per Section 2's feature-pipeline check) and
`_forward_head_status`/`_sft_forward_head` dispatch real teacher-forced
SFT when sequences are present (line 793-794, `_sft_forward_head`
definition at line 476 doing real HF seq2seq cross-entropy training, not a
stub). **CONFIRMED SFT dispatches on the real path.**

---

## 5. Hard-gate corrections checklist (PHASE1_SIGNOFF.md Section 3)

| # | Correction | Verdict |
|---|---|---|
| 1 | Add `"gogpt"` to `configs/phase1.yaml`'s `eval.baselines` | **PASS** |
| 2 | Fix unguarded `.numpy()` crash in `pipeline/feature_selection.py` | **PASS** (both call sites, lines 46 and 94) |
| 3 | Add common-vs-rare GO-term frequency stratification to `pipeline/evaluate.py` (+ real OBO so IA-weighted Fmax stops `skipped_no_obo`) | **PASS** (stratification wired into every scored arm except the legitimately-excluded gogpt arm; `go.obo_path` is now configured in `configs/phase1.yaml`) |
| 4 | Fix `_fit_reverse_retriever` to use real sequences, not protein_ids | **PASS** |
| 5 | Add pre-RAFT generation-quality gate in `pipeline/alignment.py`/`main.py` Stage 7 | **PASS** |

**5/5 hard-gate corrections confirmed fixed in the code as it stands.**
Background item 6 (bib.txt/lifecycle literature gaps) is out of scope for
this code-finishing verification and was not re-checked here.

---

## 6. New issues found (not flagged by any of the five agents)

1. **Stale comment, not a bug:** `pipeline/train.py` line 790, directly
   above the now-fixed `_fit_reverse_retriever` call, still reads "Fit
   reverse_retriever (reduced info: protein_id stands in for raw sequence,
   see above)". This contradicts the corrected behavior immediately below
   it (which now passes real `sequences` and only falls back to the
   protein_id stand-in when sequences are genuinely absent). Purely
   cosmetic/doc drift -- does not affect behavior, listed for a future
   cleanup pass, not a gate blocker.

No other new correctness, cross-file, or wiring issues were found beyond
what the five lanes already self-flagged.

---

## 7. Non-blocking follow-ups (do not block Wave 4/5)

- `pipeline/inference.py`'s `load_mean_pool_head` will fail strict
  `state_dict` loading against a checkpoint written after taxon-embedding
  wiring (standalone CLI, off the main run path).
- `pipeline/data_balance.py`'s `_class_weights` has a latent
  `ZeroDivisionError` for `count_j == 0`, unreachable via the current real
  call path (`term_vocab` always derives from `term_counts.keys()`).
- Stale comment at `pipeline/train.py:790` (Section 6 above).
- Previously-tracked background item 6 from the Wave 1 sign-off
  (bib.txt/lifecycle literature coverage) remains open and unaffected by
  this wave's code changes.

---

## Final verdict

All 5 hard-gate corrections confirmed fixed in the current code; clean
compile across every `pipeline/*.py` file and `main.py`; all 8 tests pass;
no cross-file inconsistency found between any of the five lanes' edits;
all four originally-named blunders are confirmed addressed in the code as
it stands. One cosmetic stale-comment issue found (non-blocking); three
non-blocking follow-ups carried forward (two previously flagged by the
five agents, one previously tracked as a Wave 1 background item).

wave3_gate: PASS
