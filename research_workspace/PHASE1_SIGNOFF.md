# Phase I Wave 1 Consolidated Sign-off

Prepared by: Chief PhD Sign-off Reviewer, consolidating five parallel Wave 1
review agents' outputs. Inputs read in full: `07_finetuning_lifecycle_audit.md`,
`08_bib_coverage_audit.md`, `09_guardrails_crosscheck.md`,
`10_gogpt_baseline_wiring_check.md`, `11_goalmd_requirements_checklist.md`,
`goal.md` (read-only, not edited), `GUARDRAILS.md`. Spot-checks performed
directly against the current, uncommitted working tree
(`pipeline/feature_selection.py`, `pipeline/feature_extraction.py`,
`pipeline/train.py`, `pipeline/alignment.py`, `configs/phase1.yaml`) to verify
the five reports' headline claims before relying on them — all spot-checks
confirmed the reports' findings (details under each item below).

---

## 1. goal.md-vs-code checklist summary

Full 60-row requirement-by-requirement table lives in
`research_workspace/literature/11_goalmd_requirements_checklist.md` — not
repeated here. Status counts from that audit (PHASE I scope only; PHASE II is
explicitly deferred by goal.md's own last line):

| Status | Count |
|---|---|
| BUILT-AND-WIRED | 20 |
| BUILT-BUT-NOT-WIRED | 4 |
| PARTIAL | 20 |
| NOT-BUILT | 8 |
| EXPLICITLY-DECLINED (documented, acceptable) | 8 |

**Single most load-bearing unresolved item** (per doc 11, confirmed by spot
check of `pipeline/evaluate.py`): goal.md explicitly and repeatedly demands
validating that the imbalance-aware training objective improves prediction of
**both common and rare GO functions** via Fmax/Smin/IA-weighted-Fmax/AUPRC.
`pipeline/evaluate.py` stratifies by identity bin and by GO-GPT bins, but has
**no common-vs-rare GO-term-frequency stratification anywhere**, and IA-weighted
Fmax has never been computed in any recorded run (`cafaeval` reports
`skipped_no_obo` in both recorded runs). The class-balanced/focal loss paths
are built and configured "on" by default, but their effect on rare-term
performance has never actually been measured. This is a missing *validation*
of a claim already acted on, not a missing feature — the highest-priority gap
in the whole checklist.

Two secondary wiring gaps surfaced in this wave, both confirmed by direct
read of the current code (see Required Corrections 3 and 4 below):
`ReverseRetriever` is fit on protein IDs standing in for sequences rather than
real amino-acid strings, and RAFT alignment ran after only 3 SFT epochs with
no pre-alignment generation-quality gate, producing a 100%-zero-F1 reward
signal.

---

## 2. Guardrail PASS/FAIL table

Source: `research_workspace/literature/09_guardrails_crosscheck.md`, cross-checked
against `research_workspace/GUARDRAILS.md`'s 8 named dead-ends plus the
identity-bin blend-rule match. All 8 dead-ends: **PASS** (not repeated). Two
items are flagged open/incomplete (not violations, but not yet fully honored
either) — tracked as background items, not gate failures.

| # | Guardrail | Verdict | Notes |
|---|---|---|---|
| 1 | Plain GAT on GO-term queries (-0.018 Fmax) | PASS | No GAT module anywhere; `model.py:137` explicitly disclaims it. |
| 2 | Known-annotation (PK) conditioning fed into router (actively hurts) | PASS | `term_query` never reads label tensors; `known_go_terms_list` param exists but is never passed non-`None` by any live caller. |
| 3 | DoRA / high-capacity LoRA vs plain LoRA(q,v,r=8) (no better) | PASS | No "DoRA" anywhere; config/code both use plain LoRA(q,v,r=8). |
| 4 | Dense local-evidence router conditioned on known annotations (loses to mean-pool) | PASS | `SparseTermLocalHead` is sparse (hard top-k) and unconditioned; benchmarked against mean-pool/TRIV-3 in the same run by design. |
| 5 | Two-expert MoE blend gate fit by pooled loss (actively hurts) | PASS | `pipeline/blend.py` is a static `np.where` hard rule, no learned gate, no loss, no optimizer. |
| 6 | InterPro evidence assumed-positive into headline numbers | PASS (but incomplete — open item) | Not consumed downstream at all (zero `interpro` references in `feature_extraction.py`/`feature_selection.py`/`train.py`/`evaluate.py`), so it cannot be "assumed positive" — but this also means the validated "+0.013, mostly BP" InterPro ablation arm from GUARDRAILS.md has not been re-wired yet. **Background item**, tracked in Required Correction 6. |
| 7 | Trusting GO-GPT/BioReason-Pro published numbers without re-measuring on repaired split | PASS | `pipeline/baselines_gogpt.py` re-runs the real predictor live on the repaired, identity-bin-stratified split; never cites published numbers. |
| 8 | Biological-relevance claims from raw attention without residue-swap/deletion control | PASS (currently N/A — open item) | No such claim is made yet; `SignalPeptideHead` is not trained, and the module docstring carries an explicit TODO for the residue-swap control before any attention-based claim is made. **Watch item**, tracked in Required Correction 6 (becomes a real violation only if a future wave trains this head and reports a positional finding without the control). |
| 9 | Identity-bin blend rule match (Ontologue-PK 7-bin rule vs. this repo's 5-bin rule) | PASS | Verified lossless bin-remap; no bin crosses sides (DIAMOND-preferred stays DIAMOND-preferred, neural-preferred stays neural-preferred). |

**Guardrails verdict: 9/9 PASS.** Zero dead-end repeats. Two open,
non-blocking tracking items (InterPro ablation arm not yet wired; attention
residue-swap control not yet needed because no claim is made yet).

---

## 3. Required corrections

Each item states exactly what must change, in which file, and whether it is a
**HARD GATE** (must be fixed before Wave 5's real GPU run) or a **BACKGROUND**
task (real gap, schedule for a later/parallel wave, does not block Wave 5).

1. **[HARD GATE]** Add `"gogpt"` to `configs/phase1.yaml`'s `eval.baselines` list.
   Confirmed by direct read: line 58 currently reads
   `baselines: [mean_pool, triv3]   # mandatory -- see GUARDRAILS.md`. Because
   none of the `smoke`/`full`/`full_lora` scenario blocks override `eval` at
   all, this single top-level list is what every real-run scenario resolves
   to, and `pipeline/evaluate.py`'s gate (`"gogpt" in cfg["eval"]["baselines"]`,
   line 735) is false for all of them today. The code path
   (`pipeline/baselines_gogpt.py`, `vendor/gogpt/`) is real, working
   implementation with zero execution path into it — the single most
   emphasized complaint from the project owner is otherwise unaddressed by
   any Wave 5 run. Fix: change line 58 to
   `baselines: [mean_pool, triv3, gogpt]   # mandatory -- see GUARDRAILS.md`.

2. **[HARD GATE]** Fix the unguarded `.numpy()` call on a potentially
   grad-attached tensor in `pipeline/feature_selection.py:46`
   (`train_np = train_embeddings.numpy()`). Confirmed present by direct read
   of the current file. `pipeline/feature_extraction.py`'s own docstring
   (lines 133-139) documents that when LoRA/joint fine-tuning is active (the
   `full_lora` scenario — the scenario Wave 5 must exercise to test the
   PEFT-vs-frozen comparison goal.md asks for, per checklist row 26), feature
   extraction deliberately *skips* `torch.no_grad()` and `.detach()` so the
   returned `"embeddings"` tensor stays attached to the autograd graph. Calling
   `.numpy()` on a tensor with `requires_grad=True` raises
   `RuntimeError: Can't call numpy() on Tensor that requires grad` — this will
   crash any real `full_lora` run the moment it reaches feature selection, not
   merely under rare input. Fix: guard with
   `train_np = train_embeddings.detach().cpu().numpy()` (or an explicit
   `requires_grad` check that detaches only when needed, to avoid silently
   masking an unrelated future bug).

3. **[HARD GATE]** Add common-vs-rare GO-term frequency stratification to
   `pipeline/evaluate.py`. Confirmed absent by the checklist audit (doc 11,
   row 35) and by the guardrails crosscheck's scope read of `evaluate.py`:
   stratification exists only by identity bin (`score_by_identity_bin`) and by
   GO-GPT-specific bins, never by term frequency. This is goal.md's own most
   explicitly and repeatedly stated imbalance requirement ("use Fmax, Smin,
   IA-weighted Fmax, and AUPRC to determine whether fine-tuning ESM-2 improves
   prediction of both common and rare functions") and the project has never
   measured it even once, despite the class-balanced/focal loss being
   configured "on" by default. Fix: add a term-frequency-bucket stratification
   path (analogous to `score_by_identity_bin`) to `pipeline/evaluate.py`,
   bucketing GO terms by training-set support (e.g. head/mid/tail or
   frequency-decile bins) and reporting Fmax/Smin/AUPRC per bucket; also
   configure a real GO OBO file so IA-weighted Fmax stops reporting
   `skipped_no_obo`.

4. **[HARD GATE]** Fix `pipeline/train.py`'s `_fit_reverse_retriever`
   (lines 392-416) to pass real sequences, not `protein_ids`, once real
   sequences are available. Confirmed present by direct read: the function's
   own docstring/print statement states it fits with `protein_id` standing in
   for `"sequence"` because "features['train'] only carries protein_ids +
   go_ids, not raw sequences" — but per the checklist (doc 11, row 8h/10) and
   confirmed by `pipeline/feature_extraction.py`'s current behavior,
   `feature_extraction.py` now threads real `"sequences"` through every split.
   `run_training` (line 685 per doc 11) still only passes `protein_ids`/
   `go_ids_list` into `_fit_reverse_retriever`, not the now-available real
   sequences, so `ReverseRetriever.retrieve()` returns protein IDs, not
   amino-acid strings — the GO→sequence traceability goal.md explicitly
   requires ("make sure the pipeline should be traceable the other way from
   GOs to the sequence too") does not actually return a sequence. Fix: thread
   the real `sequences` list (now present in `features['train']`) into
   `_fit_reverse_retriever`'s call site and signature so `.retrieve()` returns
   real amino-acid strings.

5. **[HARD GATE]** Add a pre-RAFT generation-quality gate to
   `pipeline/alignment.py`/`main.py`'s Stage 7 dispatch, per the fine-tuning
   lifecycle audit's recommendation (doc 07). Confirmed finding: RAFT ran
   after only 3 epochs of SFT and produced 100% zero-F1 reward signal across
   every sampled candidate — a degenerate, non-informative reward with no
   variance for rank-and-filter to exploit, which doc 07 grounds in the
   paper's own transferable criteria (§6.1 step 6's pre-alignment
   generalization check; §7.3/§7.5's loss-curve-plateau criterion; §6.8.2's
   and §6.9.4's shared requirement that reward/preference-driven methods need
   a non-degenerate reward over sampled candidates). Fix: before
   `pipeline/alignment.py`'s RAFT path is invoked from `main.py`, require a
   held-out validation decode to achieve a non-zero, pre-registered minimum
   mean per-example F1 (or percentage of validation proteins with any
   gold-term overlap) under greedy/beam decoding; if the gate fails, log and
   skip alignment rather than running it on a non-informative reward.
   **Citation-accuracy note** (not a code fix, informational): spot-checked
   `pipeline/alignment.py` directly — it does not currently misattribute RAFT
   to arXiv:2408.13296v1 anywhere (its only paper citation is to
   `02_alignment.md` §3, which correctly attributes RAFT to Dong et al. 2023,
   TMLR/arXiv:2304.06767, and explicitly states "Neither RLAIF nor RAFT
   appears in 2408.13296's visible sections"). The misattribution risk
   identified by doc 07 is in goal.md's own framing (goal.md lists "RAFT" as
   one of the techniques under "Alignment," alongside RLHF/DPO/RLAIF, in the
   same breath as its instruction to follow arXiv:2408.13296 "exactly" /
   "strictly" for "the entire paper" and "all 7 stages") — goal.md cannot be
   edited by this reviewer or any agent per its own stated rule. No future
   doc, comment, or report produced by this project should claim RAFT
   "follows exactly" 2408.13296; any such claim, if it appears in a future
   wave's output, must be corrected to cite Dong et al. (2023, TMLR) instead.
   None currently exists in code or in docs 01-06/07-11.

6. **[BACKGROUND]** Close `bib.txt` coverage gaps and the lifecycle
   Stages-1-3 literature gap in a later/parallel wave; does not block Wave 5.
   - **bib.txt coverage** (doc 08): 46 of 79 distinct citations (58%) are
     uncited anywhere in docs 01-06, including 17 of 31 user-named SOTA
     baselines (PFresGO, CLEAN, FAPM, C-HMCNN, GAT-GO/Struct2GO/HEAL/PANDA2/
     GOProFormer/ATGO+, GOBoost, DualGOFiller, ProtGPT2, ProGen2, and others).
     Doc 08 §4 provides a prioritized top-10 "add next" list (CLEAN, PFresGO,
     C-HMCNN, the structure-aware GNN family, ProGen2, ProtGPT2, GOBoost,
     DualGOFiller, FAPM, CAFA4/5 report papers) — schedule a follow-on
     literature-review pass against that list.
   - **Lifecycle Stages 1-3** (doc 07): literature docs 01-06 have zero
     dedicated coverage of Stage 1's loss-reweighting/focal-loss/
     cost-sensitive-learning menu (§3.1.3, directly relevant to Required
     Correction 3 above and to `pipeline/losses.py`/`pipeline/data_balance.py`,
     which exist as code with no grounding doc), Stage 2's model-initialization
     resource/licensing/provenance discussion (§4.3, minor gap), and Stage 3's
     optimizer/LR-schedule/epoch-checkpointing guidance (§5, a "clean, total
     gap" per doc 07, and the direct textual antecedent of the premature-RAFT
     finding in Required Correction 5). Also missing: one-line dispositions
     for Chapter 6's Half Fine-Tuning / Lamini Memory Tuning / MoE / MoA
     (§6.4-§6.7), which goal.md's "entire paper" instruction nominally covers
     but which have zero treatment in any doc. Schedule a Stage-1/2/3-focused
     literature pass; this is a real grounding gap but does not itself make
     any Wave 5 run crash or produce a silently-wrong numeric result the way
     items 1-5 do.

**Hard-gate corrections: 5. Background corrections: 1** (item 6 bundles two
related literature-coverage gaps into a single scheduled task).

---

## 4. Verdict and rationale

Zero guardrail violations were found (Section 2: 9/9 PASS) — the project
correctly avoids every previously-learned dead end. However, five concrete
items (Required Corrections 1-5) are wiring/correctness problems that would
either (a) make a real `full_lora` GPU run crash outright (Correction 2 — a
confirmed, reproducible `RuntimeError` on `.numpy()` against a grad-attached
tensor), (b) silently skip the project's single most emphasized baseline
comparison in every real run to date (Correction 1 — GO-GPT), (c) leave
goal.md's single most load-bearing, twice-stated requirement entirely
unmeasured (Correction 3 — common-vs-rare validation), (d) produce a
traceability feature that does not actually do what it claims (Correction 4 —
GO→sequence retrieval returning IDs, not sequences), or (e) have already
produced one wasted, non-informative RAFT run and would repeat that failure
on the next real run absent a gate (Correction 5). Per this review's
instructed judgment criterion, each of these is a correctness/wiring defect
that would make a real GPU run crash or produce a wrong/unvalidated result,
not merely a literature-coverage gap — so each is a hard gate for Wave 5. The
bib.txt/lifecycle-literature gaps (Correction 6) are real but schedulable in
parallel without blocking the pipeline.

Because five hard-gate corrections remain open, Wave 5 (the real GPU run)
should not proceed until Corrections 1-5 are applied and spot-verified.

status: BLOCKED
