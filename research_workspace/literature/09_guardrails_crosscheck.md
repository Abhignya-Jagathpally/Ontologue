# Guardrails cross-check: current (uncommitted) code vs. GUARDRAILS.md

Scope: this document checks the CURRENT, uncommitted content of `pipeline/model.py`,
`pipeline/alignment.py`, `pipeline/peft.py`, `pipeline/esm_encoder.py`,
`pipeline/blend.py`, `pipeline/baselines_gogpt.py`, `pipeline/external_evidence.py`
(plus the files they call into: `pipeline/feature_extraction.py`,
`pipeline/feature_selection.py`, `pipeline/train.py`, `pipeline/evaluate.py`,
`pipeline/auxiliary_heads.py`, `pipeline/data_preprocessing.py`,
`pipeline/instruction_formatting.py`) against each named failure in
`research_workspace/GUARDRAILS.md`. Method: read every named file in full,
then `grep` the whole `pipeline/` tree for each failure's signature
(`GAT`, `DoRA`, `router`/`gate`/`MoE`, known-annotation conditioning,
InterPro usage in training/eval, attention-map claims). goal.md was read
read-only and was NOT edited to produce this document.

Verdict key: **REPEATED** (the dead end is actually re-run in current code),
**NOT REPEATED** (current code avoids it, with evidence), **N/A** (not
attempted / not reached yet in current code, so the guardrail is moot for now).

---

## 1. Plain GAT on GO-term queries (known: -0.018 Fmax, implementation artifact)

**Verdict: NOT REPEATED.**

No `GAT`/graph-attention module exists anywhere in `pipeline/`. The only hit
for "GAT" in the whole tree is a comment in `pipeline/model.py:137` explicitly
disclaiming it:

> `pipeline/model.py:137-138`: "Also not a GO-graph GAT refining term queries
> (GUARDRAILS.md: -0.018 Fmax) ... this head only produces per-term logits."

`SparseTermLocalHead`'s term queries (`pipeline/model.py:177`,
`self.term_query = nn.Embedding(n_terms, key_dim)`) are a plain learned
embedding table, never refined by any graph/attention pass over the GO
hierarchy. Hierarchy information is used only post-hoc for valid-term
filtering/propagation (`pipeline/go_vocabulary.py` via
`ForwardHead._hierarchy_filter`, `pipeline/model.py:351-357`), not as a GAT
over term queries.

---

## 2. Known-annotation-conditioned "PK" idea (known: actively hurts, removing it raised IA-Fmax 0.320->0.348)

**Verdict: NOT REPEATED.**

- `SparseTermLocalHead.term_query` (`pipeline/model.py:175-177`) is explicitly
  "NOT conditioned on any known/true annotation" per its own docstring
  (`pipeline/model.py:128-129`), and the forward pass (`pipeline/model.py:192-236`)
  never reads any `known_go_ids`/label tensor — only `residue_hidden` and
  `residue_mask`.
- `ForwardHead.build_prompts`/`generate_go_terms` accept an optional
  `known_go_terms_list` parameter (`pipeline/model.py:322-332`,
  `pipeline/instruction_formatting.py:51-70`), but a repo-wide grep of every
  actual call site confirms it is never passed a non-`None` value by any
  caller that matters for predictions or training:
  - `pipeline/train.py:452`: `forward_head.build_prompts(sequences)` — no known terms.
  - `pipeline/evaluate.py:432`: `head.generate_go_terms(batch_seqs)` — no known terms.
  - `pipeline/alignment.py:106,258,339,342`: all call `build_prompts`/
    `generate_go_terms` with sequence(s) only, no known terms.
  So the "known_go_terms" feature exists as unused optionality, not as live
  PK-conditioning feeding predictions of the same labels.
- `TaxonEmbedding` (the thing that *did* work) is built but explicitly
  documented as NOT wired into training this run (`pipeline/model.py:472-487`),
  so it is not accidentally smuggling in label-adjacent conditioning either.

---

## 3. DoRA / high-capacity LoRA vs plain LoRA(q,v,r=8) (known: DoRA no better)

**Verdict: NOT REPEATED.**

- No occurrence of "DoRA" anywhere in `pipeline/`, `main.py`, or `configs/`.
- `pipeline/esm_encoder.py:22-25`: `DEFAULT_LORA_TARGET_MODULES = ["query", "value"]`,
  `DEFAULT_LORA_R = 8`, `DEFAULT_LORA_ALPHA = 8` — exactly the validated
  plain-LoRA(q,v,r=8) configuration, with an explicit comment
  (`pipeline/esm_encoder.py:21-22`): "Default LoRA placement per 03_peft.md
  section 3: attention q,v projections, rank 8 -- the best adapter-style
  result found on frozen ESM2 for this task."
- `configs/phase1.yaml`'s `full_lora` scenario (lines 93-97) sets
  `r: 8`, `lora_alpha: 8` — matching the code default, not a higher-capacity
  variant.
- `pipeline/peft.py` (decoder-side PEFT) implements prefix-tuning,
  prompt-tuning, and hand-rolled Pfeiffer adapters — all explicitly framed
  (module docstring, `pipeline/peft.py:7-15`) as mechanistically distinct
  input-space/bottleneck interventions "neither prior repo ever tried",
  not a DoRA/high-rank-LoRA retry.

---

## 4. Dense local-evidence router conditioned on known GO annotations (known: loses to frozen mean-pool at every scale)

**Verdict: NOT REPEATED.**

`SparseTermLocalHead` ("STLE", `pipeline/model.py:122-236`) is architecturally
distinct from the failed router on the two dimensions GUARDRAILS.md names:
- **Sparsity, not dense**: hard top-k residue selection per term
  (`pipeline/model.py:219-221`, `topk_scores, topk_idx = scores.topk(k, dim=-1)`,
  followed by softmax over only the top-k, not all residues) — the module
  docstring (`pipeline/model.py:134-136`) states this explicitly as the
  differentiator from "the failed dense router [that] was dense/soft over
  all residues."
- **No PK conditioning**: see item 2 above — `term_query` is a plain
  embedding, never fed known/true annotations.
- `pipeline/esm_encoder.py:1-10` and `pipeline/feature_selection.py:7-13`
  independently restate the same guardrail and confirm no learned
  pooling/routing/selection network is built over ESM2 residues in those
  files either.
- Critically, `pipeline/evaluate.py:509-523` and `pipeline/train.py` wire
  STLE so it is benchmarked against `mean_pool_baseline` and `triv3_baseline`
  in the same run (the "one discipline missing from every failed track"),
  rather than being assumed to win — i.e. even if STLE underperforms
  mean-pool again, the current code is structured to catch that, not hide it.

---

## 5. Two-expert MoE blend gate fit by pooled loss (known: actively hurts; FIX = non-learned per-identity-bin hard rule)

**Verdict: NOT REPEATED — `pipeline/blend.py` uses the hard rule, not a learned gate.**

`pipeline/blend.py` contains exactly one function, `hard_identity_bin_blend`
(`pipeline/blend.py:50-74`), implemented as a plain `np.where` select over a
per-row identity-bin label array (`pipeline/blend.py:68-74`):

```python
use_diamond = np.isin(bins_arr, list(DIAMOND_PREFERRED_BINS))
return np.where(use_diamond[:, None], S_diamond, S_neural)
```

There is no `nn.Module`, no trainable parameter, no loss function, and no
optimizer anywhere in this file — it is a static lookup table
(`DIAMOND_PREFERRED_BINS`/`NEURAL_PREFERRED_BINS`, lines 46-47) keyed purely
by the identity-bin label already computed upstream by
`pipeline/data_preprocessing.py`. The module docstring (`pipeline/blend.py:8-14`)
states it is "Ported VERBATIM ... from the sibling repo Ontologue-PK's
`scripts/gogpt_blend_and_bootstrap.py`," i.e. the already-validated fix, not
a re-derivation. `pipeline/evaluate.py:697-698` calls it directly
(`blend_scores = hard_identity_bin_blend(diamond_scores, stle_scores,
identity_bin_per_row)`) with no fitting step in between.

---

## 6. InterPro domain-evidence as an assumed-positive feature folded into headline numbers (known: not a confirmed win on a leak-repaired split — must be ablation-only, never assumed positive)

**Verdict: NOT REPEATED (currently N/A for "folded into headline numbers" — it isn't consumed downstream at all yet).**

- `pipeline/external_evidence.py` only normalizes/passes through
  `interpro_ids`/`interpro_formatted`/`ppi_formatted` columns that already
  exist on the upstream HF dataset rows (`pipeline/external_evidence.py:69-87`)
  and tracks coverage (`summarize_evidence_coverage`,
  `pipeline/external_evidence.py:114-131`). It does not fetch new InterPro
  data, and does not compute or claim any accuracy delta from it.
- A repo-wide grep for `interpro` in `pipeline/feature_extraction.py`,
  `pipeline/feature_selection.py`, `pipeline/train.py`, and
  `pipeline/evaluate.py` returns **zero hits** — InterPro evidence is not
  threaded into the embeddings (`feature_extraction.py`), not read by
  `feature_selection.py`, not used as a training input in `train.py`, and not
  scored as a feature/arm in `evaluate.py`'s metrics tables.
- So as currently wired, InterPro evidence cannot be "folded into headline
  numbers as assumed positive" because it never reaches any numeric arm at
  all — it is attached-but-unconsumed metadata. This technically satisfies
  the guardrail (no assumed-positive leakage into headline Fmax/etc.), but
  it also means the "what actually worked" item (InterPro +0.013, mostly BP)
  has not yet been re-wired as the required **ablation-only arm** either.
  Flagged below under "open items" as incomplete, not as a violation.

---

## 7. Trusting GO-GPT/BioReason-Pro's own published numbers without re-measuring on a repaired/dedup'd split (known: ~96% train/test identity overlap = homology memorization)

**Verdict: NOT REPEATED.**

`pipeline/baselines_gogpt.py` does not read or cite GO-GPT's published
scores anywhere — it loads the real GO-GPT predictor (three fallback
strategies documented in `load_gogpt_predictor`,
`pipeline/baselines_gogpt.py:245-301`) and re-runs it live on whatever
`sequences`/`go_ids_true`/`identity_bins` the caller supplies
(`score_gogpt_baseline`, `pipeline/baselines_gogpt.py:308-392`), scoring
"overall AND per identity bin" (line 316) with this project's own metric
functions. The `identity_bins` argument is explicitly documented
(`pipeline/baselines_gogpt.py:320-329`) as coming from
`pipeline/data_preprocessing.py`'s own MMseqs2/DIAMOND identity-bin split —
which `pipeline/data_preprocessing.py:1-10` confirms is the homology-aware,
cluster-leak-repaired split ("an earlier naive split was found cluster-leaky
and had to be repaired. We reuse that [method]"). So GO-GPT is being
re-measured on the repaired split, per identity bin, not trusted at face
value. `pipeline/alignment.py:7,560` separately cites the GUARDRAILS.md
InterPro2GO finding correctly (as a reason to decline RLAIF), not as a
GO-GPT-number citation.

---

## 8. Claiming biological relevance from raw attention maps without a residue-swap/deletion control (known: positional attention-sink artifact)

**Verdict: N/A — no such claim is made in current code; the guardrail is explicitly honored by declining to build the head speculatively.**

`pipeline/auxiliary_heads.py`'s module docstring (lines 3-9) names the exact
prior failure ("N-terminal attention signal" / positional-attention-sink
artifact) and commits to a genuinely-supervised classifier instead of
reading signal off raw attention. In the current code:
- `SignalPeptideHead` (`pipeline/auxiliary_heads.py:28-57`) is a plain 2-layer
  MLP over per-residue *embeddings*, not attention weights.
- `run_auxiliary_heads` (`pipeline/auxiliary_heads.py:137-187`) checks for
  per-residue embeddings and real localization labels
  (`_check_residue_embeddings`, `_check_localization_labels`) and, finding
  neither wired through yet, returns `{"status": "insufficient_inputs", ...}`
  (line 166) rather than fabricating a result.
- Where the head *would* be trained, the code explicitly flags the missing
  piece rather than skipping it silently: `pipeline/auxiliary_heads.py:180-183`,
  "NOTE: a real training loop (optimizer, loss, residue-swap/deletion
  controls per 05_architecture_novelty.md Section 3) belongs here once the
  inputs above are actually non-None." No biological-relevance claim is made
  anywhere in the current code, so there is nothing to have skipped a control
  on yet — but the comment is a load-bearing TODO: if a later wave trains this
  head without adding that control, item 8 would become REPEATED at that
  point. Flagged below as a thing to watch, not a current violation.

---

## 9. Identity-bin blend rule match (Ontologue-PK validated rule vs. current `pipeline/blend.py`)

**Required (Ontologue-PK, 7 bins):**
```
DIAMOND wins: <30, 30-50, 80-95, 95-99.9, 100
Neural wins:  no_hit, 50-80
```

**Current code (`pipeline/blend.py:46-47`, this repo's 5 coarser bins):**
```python
DIAMOND_PREFERRED_BINS = {"lt30", "30_50", "ge80"}
NEURAL_PREFERRED_BINS = {"50_80", "no_hit"}
```

**Verdict: MATCHES, under a documented, lossless bin-remap — not a mismatch.**

This repo's split (`pipeline/data_preprocessing.py` / `configs/base.yaml
data.split.identity_bins`) only has 5 bins: `{lt30, 30_50, 50_80, ge80,
no_hit}`, vs. Ontologue-PK's 7. `pipeline/blend.py:16-40`'s docstring works
through the remap explicitly: Ontologue-PK's three highest-confidence
DIAMOND bins (`80-95`, `95-99.9`, `100`) all collapse into this repo's single
`ge80` bin, and Ontologue-PK's `50-80` neural-preferred bin maps directly
onto this repo's `50_80`. Checking every bin is accounted for on the
matching side of the rule:
- DIAMOND side: `<30`->`lt30` ✓, `30-50`->`30_50` ✓, `{80-95,95-99.9,100}`->`ge80` ✓ (all three collapse to one DIAMOND-preferred bin, consistent)
- Neural side: `no_hit`->`no_hit` ✓, `50-80`->`50_80` ✓

No bin crosses sides in the remap (no bin that was DIAMOND-preferred in
Ontologue-PK ends up neural-preferred here, or vice versa). This is a
relabeling onto an already-fixed, coarser bin scheme, not a new/independent
decision, and it reproduces the validated rule's logic exactly. **No
mismatch found.**

---

## Open violations requiring action

None of the eight named failure modes are REPEATED in the current,
uncommitted code, and the identity-bin blend rule (item 9) matches the
validated Ontologue-PK rule under a documented, lossless remap.

Two non-violations worth tracking as incomplete (not dead-end repeats, but
gaps the owner should know about so they aren't mistaken for a guardrail
breach later):

1. **InterPro evidence (item 6) is attached but not yet consumed anywhere**
   (`pipeline/feature_extraction.py`/`feature_selection.py`/`train.py`/
   `evaluate.py` have zero `interpro` references). This avoids the
   "assumed-positive" failure mode by construction, but it also means the
   confirmed-working "+0.013, mostly BP" InterPro grounding from
   GUARDRAILS.md's "what actually worked" list has not been re-wired as the
   required ablation-only arm yet. Not a violation; flagged so a future wave
   wires it as an explicit ablation arm rather than skipping it forever.

2. **`pipeline/auxiliary_heads.py`'s residue-swap/deletion control is a
   documented TODO, not yet code** (`pipeline/auxiliary_heads.py:180-183`).
   No claim is made yet, so item 8 is currently N/A/NOT REPEATED. This
   becomes a real risk only if a later wave trains `SignalPeptideHead` (or
   any attention-based head) and reports a positional/N-terminal finding
   without first adding that control — worth a reminder in that wave's design
   note, per goal.md's/GUARDRAILS.md's own requirement that new designs
   state explicitly which guardrail they are avoiding.
