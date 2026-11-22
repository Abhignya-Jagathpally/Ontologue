# Alignment (RLHF/DPO/RLAIF/RAFT) for GO-term prediction

## 1. The four methods, in general LLM context

**RLHF** trains a reward model (RM) on human-labeled pairwise preferences, then
optimizes the policy against it with PPO, a clipped policy-gradient RL algorithm
(Christiano et al., 2017; Ouyang et al., 2022). Parthasarathy (2024, arXiv:2408.13296,
§6.8) describes sample→score→PPO-update, flagging instability, hyperparameter
sensitivity, and dependence on a well-defined reward signal as costs.

**DPO** removes the separate RM and RL loop: given triples (x, y_chosen, y_rejected),
it maximizes the log-likelihood-ratio margin between chosen and rejected completions
relative to a frozen reference policy, with β controlling drift (Rafailov et al.,
2023; arXiv:2408.13296 §6.9). §6.9.4 (ref. [75]) warns DPO can exploit
out-of-distribution responses and is sensitive to preference-set/output distribution
shift — relevant below.

**RLAIF** replaces human preference labels with an AI judge model's labels (Bai et
al., 2022; Lee et al., 2023), for when human labels are scarce. **RAFT** (Reward
rAnked FineTuning; Dong et al., 2023, TMLR) samples N candidates, scores each with a
reward function, keeps the best (or top-k%), and does ordinary SFT on that filtered
set — no RL loop, no pairwise loss. Neither RLAIF nor RAFT appears in 2408.13296's
visible sections; both are sourced from the primary alignment literature instead.

## 2. Applicability to GO-term prediction

GO prediction has no "human preference" in the RLHF/DPO sense — a gold label (the
curated GO annotation) usually exists, so what alignment buys an open-ended
generator (steering away from an unscorable target) is often already available here
as a supervised signal. The honest question: does a reward/preference reformulation
of that same signal add anything beyond better SFT?

- **RLHF**: No protein-GO precedent found. The closest analogue, RLXF (NeurIPS 2024
  workshop), aligns ESM-2/a VAE to *wet-lab fluorescence* for CreiLOV redesign — a
  case where no closed-form label exists and a reward model is the only way to
  inject feedback. GO annotation is the opposite: IA-weighted correctness is
  computable exactly from the label, so learning an RM to approximate something
  already computable adds instability for no information gain.
- **DPO**: Direct precedent exists. **AnnoDPO** (Jiang & Xu, 2025, arXiv:2506.07035)
  applies DPO to GO annotation after an SFT+contrastive stage: chosen = gold
  Swiss-Prot annotation, rejected = synthetic negatives (masking noise, or the
  model's own wrong high-confidence predictions). Reported gains over SFT: Fmax
  +2.7% (BP), +4.1% (CC), +3.1% (MF), with the largest relative gain (+8.7%) on
  low-frequency (long-tail) terms. No reward model needed — the implicit reward is
  the policy/reference log-ratio. Caveats: single-run numbers, no variance reported,
  negative-pair construction underspecified.
- **RLAIF**: No protein-GO precedent found. Its enabling premise — a trustworthy
  automatic judge where gold labels are missing (e.g., unannotated/IEA-only
  proteins) — is exactly where this project's guardrails report negative results:
  InterPro2GO alone loses even to the frequency baseline, and the ortholog channel
  was redundant with DIAMOND. The auxiliary "judges" already on hand are too weak or
  redundant to serve as an RLAIF reward source.
- **RAFT**: No GO-specific precedent, but ProteinZero (arXiv:2506.07459) lists RAFT
  alongside GRPO/DPO as a viable PLM fine-tuning algorithm, and its "sample, filter
  by score, retrain" shape matches the one thing GUARDRAILS.md confirms works: a
  simple, non-learned per-identity-bin selection rule beating a learned blending gate
  (Δ=+0.073, bootstrap-confirmed). RAFT is DPO without the pairwise/KL term —
  lower complexity, lower risk.

## 3. Recommendation for `pipeline/alignment.py`

**Implement RAFT first; hold DPO as a scoped, precedent-backed follow-up; do not
implement RLHF or RLAIF yet.**

RAFT reward, via the mandatory eval suite: sample N hierarchy-constrained decodings
of the GO-term-set completion per protein (reusing HC-ELO-style constrained decoding
already in the pipeline), score each with a per-example IA-weighted F1 against the
gold annotation at an operating threshold frozen from held-out-dev Fmax (Fmax/Smin/
AUPR are corpus-level curves needing a fixed threshold to decompose per-example; MCC
is a per-example-native alternative/companion reward), keep the top sample (or
top-k%) per protein, and run a second SFT pass on the filtered set. No reward model,
no RL optimizer; it extends the one mechanism GUARDRAILS already found to beat a
learned alternative.

DPO is second-choice because AnnoDPO gives real precedent with concrete Fmax numbers
— but must be re-run under this project's bar (multi-seed, Holm-Bonferroni-corrected,
benchmarked against frozen mean-pool + TRIV-3, per GUARDRAILS's "one discipline
missing" section) on the repaired, identity-bin-stratified split, not the leaky kind
that inflated GO-GPT/BioReason-Pro.

RLHF and RLAIF are not worth building now. Revisit RLHF if an unscorable target
appears — e.g. goal.md's de novo binder generation, where wet-lab/structural fitness,
not a label, is the only feedback (the RLXF case, not GO classification). Revisit
RLAIF if a validated auxiliary judge beats InterPro2GO/DIAMOND-alone on its own
merits — nothing in GUARDRAILS.md currently qualifies.

## 4. Open questions / risks

- **Reward decomposability**: Fmax/Smin/AUPR are corpus-level, threshold-chosen; RAFT/
  DPO need a per-example scalar. A threshold frozen from dev may mismatch test.
- **Reward hacking toward precision**: optimizing IA-weighted F1 could push toward
  narrower, "safer" term sets, improving Fmax while worsening Smin/coverage on
  exactly the long-tail terms this project already knows are hardest.
- **Leakage interaction**: aligning on a homology-contaminated split bakes in
  memorization, not preference — reuse the repaired, stratified split.
- **AnnoDPO is a single-run preprint**: negative-sampling underspecified, unvalidated
  at the statistical bar this project requires.
- **Novelty gap**: no published RAFT-for-GO work exists — new ground, unknown
  failure modes upfront.

## References

- Bai et al. (2022). Constitutional AI. arXiv:2212.08073.
- Christiano et al. (2017). Deep RL from Human Preferences. NeurIPS.
- Dong et al. (2023). RAFT: Reward rAnked FineTuning. TMLR, arXiv:2304.06767.
- Ferragu et al. (2025). g-DPO: Scalable Preference Optimization for PLMs. arXiv:2510.19474.
- Jiang & Xu (2025). AnnoDPO: Protein Functional Annotation Learning with DPO. arXiv:2506.07035.
- Lee et al. (2023). RLAIF. arXiv:2309.00267.
- Ouyang et al. (2022). InstructGPT. NeurIPS.
- Parthasarathy (2024). The Ultimate Guide to Fine-Tuning LLMs. arXiv:2408.13296.
- ProteinZero (2025). Self-Improving Protein Generation via Online RL. arXiv:2506.07459.
- Rafailov et al. (2023). Direct Preference Optimization. NeurIPS.
- RLXF (2024). NeurIPS workshop: aligning ESM-2/VAE to fluorescence data (CreiLOV).
- Widatalla, Rafailov & Hie (2024). Aligning protein generative models via DPO. bioRxiv.
