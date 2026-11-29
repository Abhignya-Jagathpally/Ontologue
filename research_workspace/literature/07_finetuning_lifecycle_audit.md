# 07 — Fine-Tuning Lifecycle Audit: Ontologue Pipeline vs. arXiv:2408.13296v1

Scope note: `goal.md` (line 11) requires following "all the 7 stages and the entire
paper," then explicitly carves out an exception (line 17, repeated structurally
below): "just don't get into the synthetic data and Data Augmentation parts of
it, implement rest all along with best practices." In the paper's own structure
those excluded parts are **§3.2.2 Data Augmentation**, **§3.2.3 Synthetic Data
Generation using LLMs**, and the augmentation half of **§3.5.4 Augmenting and
Annotating Data** (a combined best-practices subsection that bundles annotation,
which is in scope, with augmentation, which is not). All three are noted below,
under Stage 1, as structurally present but **not audited**, per instruction.

This document audits against the paper's **actual** 7-stage structure, read
directly from the arXiv HTML (arxiv.org/html/2408.13296v1), Chapter 2 ("Seven
Stage Fine-Tuning Pipeline for LLM") plus Chapters 3–9:

| # | Paper's stage name | Paper chapter |
|---|---|---|
| 1 | Dataset Preparation | Ch. 3 |
| 2 | Model Initialisation | Ch. 4 |
| 3 | Training Environment Setup | Ch. 5 |
| 4 | Selection of Fine-Tuning Techniques / Appropriate Model Configurations ("Partial or Full Fine-Tuning") | Ch. 6 |
| 5 | Evaluation and Validation | Ch. 7 |
| 6 | Deployment | Ch. 8 |
| 7 | Monitoring and Maintenance | Ch. 9 |

This differs from the structure assumed in several of this project's own doc
headers (e.g. doc 02's reference to "§6.8" / "§6.9" for PPO/DPO is correct, but
RLHF as a named top-level stage and RAFT/RLAIF as paper-sourced techniques are
not — see Stage 4 below). Every claim about what the paper says is sourced to a
section number fetched directly from the HTML in this session; nothing below is
paraphrased from memory of the paper's reputation.

---

## Stage 1 — Dataset Preparation (Ch. 3)

**What the paper requires** (in scope): §3.1.1 Data Collection — multi-format
ingestion (CSV, web, SQL, S3) with named tooling (pandas, BeautifulSoup+requests,
SQLAlchemy, boto3). §3.1.2 Data Preprocessing and Formatting — cleaning, missing
values, task-specific formatting (spaCy/NLTK/HuggingFace/KNIME named). §3.1.3
Handling Data Imbalance — eight named techniques: over/under-sampling (SMOTE),
**loss-function reweighting** ("modify the loss function to give more weight to
the minority class," class weights inversely proportional to class frequency),
**focal loss**, cost-sensitive learning, ensembling, stratified mini-batch
sampling, data cleaning, and using PR-AUC/F1/Cohen's Kappa instead of accuracy.
§3.1.4 Splitting Dataset — "typically using an 80:20 ratio," plus random,
stratified, k-fold, and leave-one-out splitting. §3.2.1 Data Annotation — human
vs. semi-automatic (weak supervision/Snorkel) vs. fully automatic labeling.
§3.3 Challenges — seven named, including a concrete floor: "recommends at least
1,000 samples for effective fine-tuning." §3.4 points to the LLMXplorer dataset
index. §3.5.1–§3.5.3, §3.5.5–§3.5.6 Best Practices — curated/diverse data,
preprocessing tooling, imbalance handling, ethical handling, continuous
iteration.

**Not audited per scope exclusion**: §3.2.2 Data Augmentation (embedding-based
word replacement, back-translation, adversarial perturbation, NLP-AUG), §3.2.3
Synthetic Data Generation using LLMs (prompt-engineered / multi-step generation,
with a caveat that synthetic output "should be checked for accuracy and
relevance"), and the augmentation half of §3.5.4.

**Existing-doc coverage**: none of 01–06 is a dedicated Stage-1 literature
review — this is the most significant structural absence in the set. Partial,
incidental coverage exists: doc 06 §2 covers §3.1.4 splitting in depth (97.1% of
test proteins at ≥80% identity to a training protein, empty 30–80% band — a
direct, measured violation of what a non-leaky split should look like) and doc
01 §4 flags the same GO-GPT/BioReason-Pro leakage risk for any instruction data
drawn from `wanglab/gogpt-training-data`. Doc 05 touches imbalance indirectly by
discussing rare/long-tail GO terms as an evaluation axis (§5, NMI/ARI/ASW), not
as a training-objective design question. §3.1.3's actual menu — class-weighted
loss, focal loss, cost-sensitive learning — has no literature doc treatment
anywhere in 01–06, despite `pipeline/losses.py` and `pipeline/data_balance.py`
existing as code and despite goal.md explicitly naming this requirement
("Address imbalance through training objectives").

**Gap**: §3.1.1/§3.1.2 (collection, cleaning, formatting) and §3.2.1 (annotation
methodology) have zero literature-doc coverage — they are implemented in code
(`pipeline/data_loading.py`, `data_preprocessing.py`) without a grounding note
explaining *why* those choices match or depart from §3.1.1–§3.2.1's menu. More
consequentially, §3.1.3's loss-function-level imbalance techniques (focal loss,
class reweighting, cost-sensitive learning) are the paper's literal answer to
goal.md's imbalance requirement, and no doc in 01–06 cites or evaluates them
against this project's GO-term frequency distribution — `pipeline/losses.py`
exists in the repo but has no companion literature-grounding doc.

---

## Stage 2 — Model Initialisation (Ch. 4)

**What the paper requires**: §4.1 — environment setup, dependency install,
import libraries, select a pretrained model, download, load into memory, run a
task. §4.2 — tooling (HuggingFace Transformers, PyTorch, TensorFlow). §4.3 —
named challenges: task alignment, understanding the base model, licensing,
architecture fit, resource needs (gives a concrete example: "16GB of memory for
Llama 3 8B"), privacy, cost, quantisation, pretraining-data provenance, bias.
§4.4 — four linked tutorials (summarisation w/ Llama 3, HF basics, PyTorch
fine-tuning, TF transformers).

**Existing-doc coverage**: no dedicated doc. The *decision* of which pretrained
model to initialize from (ESM2 vs. ProtTrans/Ankh, which capacity point 8M→3B)
is argued in doc 01 §1 and doc 03 §2 via Schmirler et al. (2024) and this
project's own capacity-ladder results — this substantively answers §4.3's "task
alignment" and "architecture fit" challenges, just not under a Stage-2 heading
or with reference to §4's own text.

**Gap**: §4.3's resource-needs and licensing/provenance challenges (memory
footprint per capacity point, ESM2's license, UniRef pretraining-data
provenance) are not discussed anywhere in 01–06. This is a minor gap relative to
Stage 1/3/4, since §4 is mostly generic HF-tooling boilerplate rather than a
locus of research decisions.

---

## Stage 3 — Training Environment Setup (Ch. 5)

**What the paper requires**: §5.2 — hardware/environment (GPU/TPU, CUDA/cuDNN,
VRAM, distributed training, cooling/power). §5.3 — hyperparameters (learning
rate, batch size, epochs) with §5.3.1 naming four tuning methods (random search,
grid search, Bayesian optimisation, automated comparison tuning). §5.4 —eight
optimiser/loss options with explicit tradeoffs, §5.4.8 naming **AdamW**
("decoupled weight decay for better regularisation, suited to fine-tuning") as
the fine-tuning-appropriate choice over plain Adam (§5.4.7, "memory-intensive").
§5.6 Best Practices — LR schedules with warmup/decay, batch-size tradeoffs,
**"regularly save model weights at various intervals across 5-8 epochs to
capture optimal performance without overfitting"**, **"implement early stopping
mechanisms to halt training once the model performance starts to degrade on the
validation set,"** automated tuning tools, parallelism, monitoring, mixed
precision, reproducibility.

**Existing-doc coverage**: none of 01–06 engages §5 at all — no doc discusses
optimiser choice, LR schedule, batch size, or (critically) the §5.6 epoch/
early-stopping guidance. Doc 01 §3 mentions "multi-seed with Holm-Bonferroni
correction" as a statistical discipline, which is adjacent to but not the same
as §5's hyperparameter-tuning methodology (§5.3.1).

**Gap**: this is a clean, total gap. Goal.md explicitly calls for "optimally
tuning the hyperparameters by thoroughly researching the literature" with "a
separate set of PhD agents" — none of 01–06 delivers on this for Stage 3's
actual content (optimiser selection rationale, LR/batch-size/epoch tuning
method, §5.6's checkpoint-and-early-stop discipline). This gap is the direct
textual antecedent of the Stage-4/alignment failure analyzed below: §5.6's own
"5-8 epochs" checkpointing cadence was not met (3 epochs run), and no doc
flagged that departure before RAFT was invoked.

---

## Stage 4 — Selection of Fine-Tuning Techniques and Model Configurations (Ch. 6)

**What the paper requires**, by subsection: §6.1 gives a 9-step workflow whose
step 6 is "regularly evaluate the model's performance on a validation set to
ensure it generalises well to unseen data" and step 7 is "apply PPO or DPO" —
i.e., the paper's own workflow places a validation-generalization checkpoint
*before* alignment, as a procedural step, not a numeric gate. §6.2 — task- vs.
domain-specific strategy selection. §6.3 PEFT — §6.3.2 LoRA (rank `r` needs
careful tuning, no formula given), §6.3.3 QLoRA (quantizes base to 4-bit,
cites "a reduction from 96 to 5.2 bits per parameter"), §6.3.4 DoRA (magnitude/
direction decomposition, `use_dora=True` in `LoraConfig`, claimed to match full
fine-tuning more closely than LoRA without added inference latency), §6.3.5
Multiple Adapters (concatenation/linear-combination/SVD merging). §6.4 Half
Fine-Tuning (alternating frozen/trainable halves per round). §6.5 Lamini Memory
Tuning (frozen backbone + "massive mixture of memory experts" via cross-
attention, aimed at hallucination/fact recall). §6.6 Mixture of Experts
(Mixtral 8x7B: 8 experts, top-2 routing, 47B total/13B active). §6.7 Mixture of
Agents (proposer/aggregator LLM layers). §6.8 PPO — clipped surrogate objective,
HF TRL implementation; named limitations in §6.8.2: "it can still encounter
convergence issues, particularly in highly dynamic or complex environments,"
"incorrect settings can lead to suboptimal policy outcomes or instability," and
**"PPO's effectiveness is heavily reliant on a well-defined reward signal to
guide the learning process."** §6.9 DPO — reward-free preference optimization
over (prompt, chosen, rejected) triples; §6.9.4, summarizing ref. [75], states
DPO "may yield biased solutions by exploiting out-of-distribution responses"
and that empirically its performance "is notably affected by shifts in the
distribution between model outputs and the preference dataset" — this is the
paper's single most relevant passage to Point 4 below. §6.10 ORPO — despite the
name, covers only pruning (weight/unit/filter pruning; §6.10.1 pre-training vs.
post-training vs. dynamic pruning timing; §6.10.2 benefits; §6.10.3 challenges).
The paper never uses the words "structured" or "unstructured" pruning — doc 04's
framing of that dichotomy is this project's own synthesis layered onto §6.10's
unit/filter (structured) vs. weight (unstructured) examples, not a term the
paper itself uses.

**Existing-doc coverage**: PEFT (§6.3) is covered well by doc 03, which
correctly attributes LoRA/QLoRA/DoRA to §6.3.2–§6.3.4 lineage and goes further
than the paper (placement/depth/quantization ablations not in §6.3 at all).
Alignment (§6.8–§6.9) is covered by doc 02, correctly citing §6.8 for PPO
instability/reward-dependency and §6.9.4/[75] for DPO's OOD-exploitation and
distribution-shift sensitivity — doc 02's citations check out against the text
fetched in this session. Pruning (§6.10) is covered by doc 04, scoped correctly
to Phase II deferral. **§6.4 Half Fine-Tuning, §6.5 Lamini Memory Tuning, §6.6
Mixture of Experts, and §6.7 Mixture of Agents have zero coverage in any of
01–06** — these are named, numbered techniques in the paper's own Stage 4 that
this project has not evaluated, adopted, or explicitly rejected with a reason.

**Gap**: (a) HFT/Lamini/MoE/MoA, as above — four of ten Chapter 6 subsections
are simply absent from the literature review, which matters because goal.md
asks to follow "the entire paper" through Stage 4. At minimum each deserves a
one-line disposition (e.g., "MoE/MoA are architecture-scaling techniques for
multi-task decoder-only LLMs, not applicable to a single-task GO-classification
head — rejected on relevance, not tested"), which does not currently exist
anywhere in the repo. (b) **RAFT does not appear anywhere in 2408.13296v1** —
confirmed again in this session across all of Chapter 6's visible text (§6.1
step 7 names only PPO/DPO; no RAFT, no RLAIF, no RLHF as a named top-level
method). Doc 02 already states this correctly ("Neither RLAIF nor RAFT appears
in 2408.13296's visible sections"). This means **the project's actual RAFT
implementation in `pipeline/alignment.py` is not paper-grounded at all** — it is
grounded in Dong et al. (2023, TMLR) per doc 02, which is legitimate as primary
literature, but any claim that RAFT usage "follows exactly what's laid out" in
arXiv:2408.13296 (goal.md's own stated bar) is false on its face: the paper's
Stage 4 offers only PPO and DPO as reward/preference-driven methods, and its
only quantified guidance on reward-driven methods' failure modes is written
about PPO (§6.8.2) and DPO (§6.9.4) — guidance that transfers to RAFT by
mechanism-analogy (addressed in the verdict section below), not by citation.

---

## Stage 5 — Evaluation and Validation (Ch. 7)

**What the paper requires**: §7.1 — five-step evaluation loop (choose metrics,
monitor loss curve, validate each epoch, compare train/val, tune
hyperparameters). §7.2 — cross-entropy as the base metric (§7.2.1), plus §7.2.2
"advanced" metrics: perplexity, factuality, LLM uncertainty, prompt perplexity,
RAG-specific context/completeness/attribution metrics, "data error potential,"
safety metrics (→ §7.8–§7.9). §7.3 Understanding the Training Loss Curve — the
paper's own description of a healthy curve: **"followed by a gradual decline and
eventual plateau"**; §7.3.1 names three failure patterns to watch for directly
off the curve shape — underfitting (loss stays high), overfitting (train falls,
val rises), and fluctuation (high LR or noisy gradients); §7.3.2 lists
mitigations (regularization, early stopping, dropout, cross-validation, batch
norm, more data); §7.3.3 attributes fluctuation to stochastic gradient noise,
mitigated by LR scheduling and gradient clipping. §7.4 Running Validation Loops
— evaluate at end of each epoch, log metrics, optional early stop if validation
loss plateaus for N epochs. §7.5 — "indicates good model generalisation if both
training and validation metrics improve and plateau" as the explicit positive
signal; divergence (train improves, val worsens) as the explicit negative
signal. §7.6 — LR (example value "2e-4... can vary"), batch size, epoch count,
optimiser (Paged ADAM for memory), dropout/weight decay/warmup; §7.6.1 flags
data quality/repetition bias. §7.7 — generic NLU/NLG benchmarks (GLUE,
SuperGLUE, HellaSwag, TruthfulQA, MMLU, ~20 more in Table 7.1) — not
protein-relevant. §7.8–§7.9 — safety benchmarking (DecodingTrust, Llama
Guard/ShieldGemma/WildGuard) — not applicable to this project's task.

**Existing-doc coverage**: doc 06 covers the *metrics* half of Stage 5 well and
goes beyond the paper where the paper is inapplicable (Fmax/Smin/AUPR/AUC/MCC,
Holm-Bonferroni correction across metric×ontology cells, bootstrap 95% CI —
none of which appear in §7.2's generic-NLG metric list, correctly, since §7.2 is
written for generic text generation, not multi-label structured prediction).
Doc 06 §3's InterPro revalidation design (two-arm ablation, 5 seeds, same
split) is a direct, sound instantiation of §7.1's "compare training and
validation metrics" loop, generalized correctly to this project's own metric
battery. **No doc anywhere in 01–06 engages §7.3's loss-curve-shape diagnostic
or §7.4/§7.5's per-epoch validation-tracking discipline** — i.e., the one part
of Stage 5 most directly relevant to judging whether 3 epochs of SFT was
"enough," per the paper's own criteria, is unaddressed by the literature review
set.

**Gap**: §7.3's loss-curve-shape criterion ("gradual decline and eventual
plateau" as the readiness signal) and §7.5's "improve and plateau" criterion are
exactly the operational test that should have gated the RAFT run described in
Point 4, and neither is cited, discussed, or operationalized into a check
anywhere in 01–06 or (per the task's own description of the session's finding)
in the actual training run.

---

## Stage 6 — Deployment (Ch. 8)

**What the paper requires**: §8.1 — deployment steps (integration, security,
monitoring setup). §8.2 — cloud providers. §8.3 — six inference-optimization
subsections: §8.3.1 on-prem GPU, §8.3.2 distributed/torrent-style (Petals),
§8.3.3–§8.3.4 WebGPU/WebLLM browser-side inference, **§8.3.5 Quantised LLMs**
("a technique utilised to reduce the size of an AI model"), §8.3.6 vLLM
(PagedAttention, block-level KV-cache management). §8.4 — key considerations
(infrastructure, scalability, cost, performance, security, maintenance,
compliance, support).

**Existing-doc coverage**: doc 04 explicitly addresses §8.3.5 (PTQ for the
frozen ESM2 encoder), correctly scoped: "Everything else... is a Phase II
(deployment/serving) concern, not a Phase I concern" given the project's actual
bottleneck (shared-GPU courtesy and home-disk pressure, not inference latency).
This is a reasonable, explicitly-justified deferral, not a silent gap — §8's
other subsections (cloud providers, WebGPU, vLLM, §8.4) are correctly judged
inapplicable to a Phase I research pipeline and are not expected to have doc
coverage yet; Phase II (the hosted-website duplicate, goal.md's own two-phase
split) is the natural venue.

**Gap**: none material for Phase I; flag for Phase II that §8.3.6 (vLLM) and
§8.4's security/compliance considerations will need a literature note once the
Ontologue-website duplicate is built.

---

## Stage 7 — Monitoring and Maintenance (Ch. 9)

**What the paper requires**: §9.1 — 12-step monitoring/maintenance checklist
(baselines, performance/accuracy monitoring, logging, alerting, feedback loops,
security, drift detection, versioning). §9.2 — functional (§9.2.1), prompt
(§9.2.2), response (§9.2.3) monitoring, alerting thresholds (§9.2.4), monitoring
UI (§9.2.5); notably admits "continuous monitoring remains inadequately
implemented in most cases" even in deployed industry systems. §9.3 Updating LLM
Knowledge — §9.3.1 names **periodic retraining** and **trigger-based
retraining** as the two update mechanisms (trigger-based = retrain when
monitored performance degrades past a threshold — the paper's only explicit
statement of a feedback loop anywhere in its 7 stages); §9.3.2 fine-tuning/
active-learning as additional update methods; §9.3.3 flags data quality/bias,
compute cost, downtime, and version control as considerations. §9.4 — forward-
looking remarks on continuous/meta-learning, hardware, academia-industry
collaboration.

**Existing-doc coverage**: none of 01–06 addresses Stage 7 at all.

**Gap**: total, but appropriately so for Phase I — Monitoring and Maintenance
is a post-deployment concern and this project has not deployed anything yet
(Phase II is explicitly the deployment target per goal.md's PHASE II section).
Flagging for completeness per the task's instruction to audit all 7 stages, not
because it is currently actionable: §9.3.1's "trigger-based retraining" concept
is the paper's one genuine stage-to-stage feedback mechanism, and it is worth
noting now, for Phase II design, that the paper frames retraining triggers
around *deployed-model* performance degradation — not around a pre-deployment
gate between SFT and alignment, which is a different question (addressed next).

---

## SFT-before-alignment readiness verdict

**The finding under audit**: RAFT (`pipeline/alignment.py`) was run after 3
epochs of SFT of a flan-t5-small decoder on ESM2-encoded-sequence → sorted-GO-ID
text, and **every sampled candidate scored exactly 0.0 F1** against gold labels.

**What 2408.13296v1 actually says, verbatim, with sections**:

1. **§6.1, step 6** (the paper's own fine-tuning workflow, immediately preceding
   step 7, "apply PPO or DPO"): *"Regularly evaluate the model's performance on
   a validation set to ensure it generalises well to unseen data."* This is a
   procedural precondition stated as part of the same numbered workflow that
   leads into alignment — the paper's workflow places a generalization check
   immediately before the alignment step, not as an optional afterthought.

2. **§5.6** (Training Setup best practices): *"Regularly save model weights at
   various intervals across 5-8 epochs to capture optimal performance without
   overfitting,"* and *"implement early stopping mechanisms to halt training
   once the model performance starts to degrade on the validation set."* The
   paper does not give a universal minimum epoch count for all tasks (it gives
   no number specific to protein sequence-to-text generation — there is none to
   cite, and claiming otherwise would repeat exactly the failure mode this
   audit exists to catch). But §5.6's own checkpointing cadence — "across 5-8
   epochs" — is the only concrete epoch-scale figure the paper anchors to
   normal SFT practice anywhere in its text, and it describes a span nearly
   double to triple what was run (3 epochs) before alignment was invoked.

3. **§7.3/§7.3.1/§7.5** (Evaluation and Validation): the paper's criterion for
   "the model is behaving as expected" is the loss-curve shape — *"a gradual
   decline and eventual plateau"* (§7.3.1) — and the positive generalization
   signal is *"if both training and validation metrics improve and plateau"*
   (§7.5). Nothing in the described incident indicates this check was run or
   passed before RAFT was invoked; **the empirical result (100% of sampled
   candidates at 0.0 F1) is itself conclusive evidence this check would have
   failed had it been run**, since it demonstrates the decoder is not yet
   producing outputs with any measurable overlap with gold labels — the
   opposite of "generalises well to unseen data" (§6.1 step 6).

4. **§6.8.2** (PPO limitations): *"PPO's effectiveness is heavily reliant on a
   well-defined reward signal to guide the learning process."* RAFT's reward is
   well-*defined* (IA-weighted/F1 against gold, per doc 02 §3) but, at this
   checkpoint, uniformly **zero in realized value** across the entire sampled
   population — there is no variance for a rank-and-filter method to exploit.
   This is the same class of failure the paper names for PPO (a reward signal
   that cannot guide learning), transferred by mechanism, not citation, to
   RAFT: both are reward/score-driven selection over sampled completions, and
   both require the reward to actually discriminate among samples to produce a
   usable training signal.

5. **§6.9.4** (DPO, summarizing ref. [75]) — the single most directly
   transferable passage: DPO *"may yield biased solutions by exploiting
   out-of-distribution responses,"* and is empirically *"notably affected by
   shifts in the distribution between model outputs and the preference
   dataset."* RAFT shares DPO's core assumption — that the policy's sample
   distribution already has some overlap with the region the reward function
   scores favorably, so that filtering ("keep the best of N") has something
   non-degenerate to select among. **A 100%-zero-F1 sample population is the
   limiting, total-failure case of exactly the distribution-shift problem
   §6.9.4 describes**: the model's output distribution has *zero* measured
   overlap with the gold-label distribution the reward is built from, so RAFT's
   filtering step has nothing to rank — it is not "picking the best bad
   candidate for useful self-distillation," it is sampling noise uniformly
   outside the region where the reward is informative, and retraining on the
   nominal "top-k%" of a uniformly-zero population teaches the model nothing
   about gold-label structure. Whatever RAFT's second SFT pass learns from that
   filtered set is learned from an arbitrary tie-break among failures, not from
   a preference signal.

**Verdict: yes, 3 epochs of SFT was premature for alignment, by the paper's own
stated criteria, even though the paper names no protein-specific epoch
threshold.** The paper offers three independent checks that should gate any
move from SFT to PPO/DPO (and, by direct mechanism-analogy, RAFT): the §6.1
step-6 procedural generalization check, the §7.3/§7.5 loss-curve-plateau
criterion, and (for reward/preference-driven methods specifically) a
non-degenerate, variance-bearing reward over sampled candidates, which §6.8.2
and §6.9.4 both independently assume and require. None of these three was
satisfied: no validation-generalization check gated the RAFT call; the SFT run
stopped at half-to-a-third of the paper's own normal checkpointing span (§5.6)
with no stated loss-curve justification; and the reward realized over sampled
candidates was uniformly zero, which is the textbook degenerate case of the
distribution-shift failure §6.9.4 names for DPO.

**What should change, concretely**:

- **More SFT epochs, gated by §7.3's own criterion, not a fixed count.** Do not
  pick a new fixed epoch number (e.g., "run 8 instead of 3") as a substitute for
  the actual check — that repeats the same error in the opposite direction. Per
  §5.6/§7.4, checkpoint every epoch and evaluate on held-out validation; per
  §7.3.1/§7.5, continue SFT until the validation loss curve shows "a gradual
  decline and eventual plateau," not until an epoch count is hit.
- **Add an explicit generation-quality gate before RAFT is allowed to run**,
  operationalizing §6.1 step 6's otherwise-vague "ensure it generalises well."
  Concretely: before `pipeline/alignment.py` is invoked, require that a held-out
  validation decode achieves a **non-zero, pre-registered minimum** mean
  per-example F1 (or percentage of examples with any gold-term overlap) against
  gold GO-ID sets — e.g., require that at least some minority of validation
  proteins already produce a non-empty, partially-correct GO-ID set under
  greedy/beam decoding before any sampling-for-reward step is attempted. This
  converts "the model generalizes" from an unchecked assumption into a
  measurable precondition, consistent with doc 02 §4's own flagged open risk
  ("reward decomposability... a threshold frozen from dev may mismatch test")
  but addressing the more basic precondition doc 02 did not anticipate: that the
  reward could be uniformly zero rather than merely miscalibrated.
- **Diagnose before re-running, not just "train longer."** A 100%-zero-F1
  sample population at epoch 3 is also consistent with a decoding/formatting
  mismatch unrelated to epoch count (e.g., GO-ID vocabulary not actually
  reachable by flan-t5-small's tokenizer at this checkpoint, or sorted-ID string
  format not yet learned at all vs. partially learned) — §7.3's loss curve
  itself (declining-but-not-plateaued vs. flat-and-high vs. diverging) is the
  cheapest available diagnostic to distinguish "needs more epochs" from "wrong
  objective/format," and should be inspected before assuming more epochs alone
  fixes it. This diagnostic step is not something 2408.13296 states explicitly
  for this exact fork, but it follows directly from applying §7.3.1's own three
  named loss-curve failure patterns (underfitting/overfitting/fluctuation) to
  this checkpoint before spending more compute on either more SFT or another
  RAFT pass.
- **Treat RAFT's absence from the paper as license to be more conservative, not
  less.** Since RAFT is not discussed in 2408.13296 at all (confirmed above,
  Stage 4), there is no paper-stated epoch/convergence threshold specific to
  it — the project cannot cite the paper for a RAFT-specific number and should
  not claim one. What the paper does provide, and what transfers soundly, is
  the general principle shared by §6.8.2 and §6.9.4: a reward/preference-driven
  stage needs a policy whose outputs already show *some* measurable, non-zero
  relationship to the reward's positive region. That is the correct, paper-
  grounded bar for "ready," and it is a sufficient, falsifiable gate on its own
  — it does not require inventing an epoch number the paper never states.

## References

All section numbers and quotations above are taken directly from
arxiv.org/html/2408.13296v1 (Parthasarathy, V. B., Zafar, A., Khan, A., Shahid,
A. (2024). *The Ultimate Guide to Fine-Tuning LLMs from Basics to
Breakthroughs: An Exhaustive Review of Technologies, Research, Best Practices,
Applied Research Challenges and Opportunities.* arXiv:2408.13296), fetched in
full across Chapters 1–12 in this session (2026-11-24). Project-internal
sources cross-referenced: `goal.md` (scope and exclusion instruction);
`research_workspace/literature/01_finetuning_transfer_instruction.md`,
`02_alignment.md`, `03_peft.md`, `04_quant_pruning.md`,
`05_architecture_novelty.md`, `06_sota_targets_and_interpro_revalidation.md`
(existing literature docs, read and cited by section throughout); Dong et al.
(2023), RAFT: Reward rAnked FineTuning, TMLR/arXiv:2304.06767 (RAFT's actual
primary source, since 2408.13296 does not cover RAFT).
