# PEFT for ESM2 -> GO-term prediction

## 1. The methods

**LoRA** (Hu et al., 2022) freezes the base weight matrix `W` and learns a
low-rank update `W + BA`, with `B in R^{d x r}`, `A in R^{r x k}`, `r << d`.
Only `A, B` are trained, so memory/compute scale with `r`, not `d`. It is the
de-facto PEFT default across the field and is treated by Parthasarathy et al.
(2024, arXiv:2408.13296, Ch. "Parameter-Efficient Fine-Tuning") as the
reference method against which every other PEFT variant is benchmarked.

**QLoRA** (Dettmers et al., 2023) is not a different adapter — it is LoRA
applied on top of a 4-bit (NF4) quantized frozen base, with paged optimizers
and double quantization to keep the frozen weights in low memory while the
LoRA deltas stay in fp16/bf16. Its contribution is a memory/compute saving
at fine-tune time, not a different expressivity mechanism.

**Bottleneck adapters** (Houlsby et al., 2019) insert small
down-project -> nonlinearity -> up-project modules after attention and/or FFN
sub-layers, with a residual connection, trained while the backbone is frozen.
**DoRA** (Liu et al., 2024) decomposes `W` into magnitude and direction and
applies the LoRA-style low-rank update only to the directional component,
reporting gains over vanilla LoRA on several LLM benchmarks — but it is still
in the adapter-capacity family, not a new mechanism.

**Prefix-tuning** (Li & Liang, 2021) prepends trainable continuous vectors to
the key/value cache of every transformer layer, originally for autoregressive
generation (GPT-2, BART). **Prompt-tuning** (Lester et al., 2021) is the
lighter-weight sibling: trainable "soft tokens" are prepended only to the
input embedding layer, with no per-layer intervention. Both leave 100% of
backbone weights frozen. Because the original prefix-tuning experiments were
generation-only, **P-Tuning v2** (Liu et al., 2022, arXiv:2110.07602) is the
relevant extension showing per-layer prefix tuning is viable for encoder-only
NLU tasks at various scales — directly applicable to ESM2, which is a
BERT-style bidirectional encoder, not a decoder.

## 2. What's actually new to try here

GUARDRAILS.md already closes off two axes decisively: (a) plain LoRA on
`q,v` at `r=8` is the best *adapter-style* result found on frozen ESM2 for
this task, and (b) escalating *capacity* within that same family — DoRA, or
LoRA at `r=16` on *all* layers — did not beat it. A from-scratch dense
"local evidence router" also lost to a frozen mean-pool baseline at every
scale from 8M to 3B params. The throughline across these failures is that
*more trainable parameters and more architectural cleverness, injected the
same way, keep losing to doing less.* Re-running "bigger LoRA" or "a fancier
adapter" is explicitly ruled out.

Three genuinely untested axes remain, and they are different in kind, not
just in size:

- **LoRA placement (not capacity).** Every prior run targeted attention
  `q,v` projections. Nobody tried LoRA on the **MLP** sub-layers
  (`intermediate.dense`, `output.dense`) or on **only the last `k` ESM2
  layers**, while holding rank fixed at `r=8` (the ceiling rank already
  established). Wenzel et al. (2024) show, via probing, that
  task-relevant functional information in PLM transformers concentrates in
  later layers rather than being spread uniformly — which argues for
  testing *where* the rank-8 budget is spent, not how much budget there is.
  This is an orthogonal manipulation to the ones already falsified.

- **QLoRA, specifically the quantization.** All prior LoRA experiments were
  full-precision (fp16/bf16) LoRA. The *quantized-base* half of QLoRA — NF4
  base weights + LoRA deltas — was never run. On this project's capacity
  ladder, quantization is irrelevant at 8M-150M (not memory-bound) but
  becomes a real question at 650M-3B, where it is the only mechanism in this
  chapter that targets *compute cost* rather than *accuracy ceiling*. It
  should be scoped as an efficiency ablation (does Fmax degrade when the
  frozen base is 4-bit?), not as another attempt to beat the LoRA ceiling.

- **Prefix/prompt-tuning.** Neither appears anywhere in either prior repo.
  Prompt-tuning (soft virtual tokens prepended to the ESM2 input, before
  mean-pooling) and P-tuning-v2-style per-layer prefixes are mechanistically
  distinct from LoRA: they do not touch any weight matrix, they only modify
  what the frozen encoder *sees* at its input/each layer's attention. Given
  that every weight-space intervention so far has underperformed or merely
  matched a frozen baseline, testing an input-space intervention is a
  legitimately different hypothesis, not a repeat.

## 3. Recommendation for `pipeline/peft.py`

Implement one `PEFTConfig` abstraction (HF `peft` library backend) with four
mutually exclusive modes, each isolating exactly one variable against the
established `lora_qv_r8` reference and the mandatory frozen-mean-pool/TRIV-3
baselines:

1. `lora_mlp_r8` vs `lora_qv_r8` — same rank, same layer count, different
   `target_modules` (MLP `intermediate.dense`/`output.dense` instead of
   `query`/`value`). Isolates **placement**, not capacity.
2. `lora_qv_r8_lastk` (k in {4, 8}) vs `lora_qv_r8_all` — same target
   modules and rank, different layer depth. Isolates **depth**.
3. `qlora_nf4_qv_r8` vs `lora_qv_r8` fp16 — run only at 650M and 3B scale.
   Isolates **quantization cost**, reported as a delta-Fmax-per-GB-saved
   efficiency number, not a leaderboard entry.
4. `prompt_tuning_n{8,16,32}` and `ptuning_v2_qv_layers` vs frozen mean-pool
   — isolates **input-space vs weight-space** adaptation entirely, with no
   LoRA weights at all.

Every variant must be scored with `cafaeval`, multi-seed, Holm-corrected,
against frozen mean-pool + TRIV-3 in the same run, per the discipline
GUARDRAILS.md flags as missing from every failed track.

## 4. Open questions / risks

- If `lora_qv_r8` is genuinely at an architectural ceiling for this encoder
  and task, none of the above may move Fmax meaningfully — the pay-off is
  mainly interpretability (which axis, if any, matters) rather than a
  guaranteed win, and that should be stated up front in results, not
  discovered after the fact.
- Prompt/prefix tuning historically close the gap to full fine-tuning only
  at large model scale (Lester et al., 2021); at 8M-35M ESM2 it may
  underperform even the frozen baseline, which is itself informative but
  should not be mistaken for a bug.
- QLoRA quantization noise interacting with an already-small `r=8` update,
  then compounded by mean-pooling over residues, is a plausible failure
  mode distinct from quantization error in generative LLMs — worth a sanity
  check against full-precision LoRA at matched seeds before trusting any
  delta.
- None of this should be run as a fifth architecture hunt; each config
  change must name, in its own design note, which GUARDRAILS.md entry it is
  distinguishing itself from and why.

## References

- Hu, E. J., Shen, Y., Wallis, P., et al. (2022). *LoRA: Low-Rank Adaptation
  of Large Language Models.* ICLR 2022 / arXiv:2106.09685.
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). *QLoRA:
  Efficient Finetuning of Quantized LLMs.* NeurIPS 2023 / arXiv:2305.14314.
- Houlsby, N., Giurgiu, A., Jastrzebski, S., et al. (2019). *Parameter-
  Efficient Transfer Learning for NLP.* ICML 2019 / arXiv:1902.00751.
- Li, X. L., & Liang, P. (2021). *Prefix-Tuning: Optimizing Continuous
  Prompts for Generation.* ACL 2021 / arXiv:2101.00190.
- Lester, B., Al-Rfou, R., Constant, N. (2021). *The Power of Scale for
  Parameter-Efficient Prompt Tuning.* EMNLP 2021 / arXiv:2104.08691.
- Liu, S.-Y., Wang, C.-Y., Yin, H., et al. (2024). *DoRA: Weight-Decomposed
  Low-Rank Adaptation.* ICML 2024 / arXiv:2402.09353.
- Liu, X., Ji, K., Fu, Y., et al. (2022). *P-Tuning v2: Prompt Tuning Can Be
  Comparable to Fine-tuning Across Scales and Tasks.* ACL 2022 /
  arXiv:2110.07602.
- Parthasarathy, V. B., Zafar, A., Khan, A., Shahid, A. (2024). *The
  Ultimate Guide to Fine-Tuning LLMs from Basics to Breakthroughs.*
  arXiv:2408.13296.
- Schmirler, R., Heinzinger, M., Rost, B. (2024). *Fine-tuning protein
  language models boosts predictions across diverse tasks.* Nature
  Communications 15:7407.
- Wenzel, M., Grüner, E., Strodthoff, N. (2024). *Insights Into the Inner
  Workings of Transformer Models for Protein Function Prediction.*
  Bioinformatics btae031 / arXiv:2309.03631.
- Lin, Z., Akin, H., Rao, R., et al. (2022/2023). *Evolutionary-scale
  prediction of atomic level protein structure with a language model
  (ESM2).* bioRxiv 2022.07.20.500902 / Science 2023.
