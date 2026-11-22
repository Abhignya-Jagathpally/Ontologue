# Guardrails — do not re-run these

Consolidated from two prior repos: `/home/aj0486@students.ad.unt.edu/PFA` and
`/home/aj0486@students.ad.unt.edu/Ontologue-PK`. These are not a backlog — they
are experiments already run, with a result already known. Any new design in
this repo must say explicitly, in its design note, which of these it is
avoiding and why it expects a different outcome this time.

## Failed architectures / ideas (do not re-try as-is)

| Idea | Result | Source |
|---|---|---|
| GO-graph GAT refining term queries | -0.018 Fmax (query overwrite bug, not a real test) | PFA |
| Learned slot pooling (8 residue slots) | -0.010, inconclusive | PFA |
| Ortholog / comparative-genomics channel | -0.004, redundant with DIAMOND | PFA |
| Sparse autoencoder on residue embeddings | dictionary not actually sparse (371 dense latents) | PFA |
| ProstT5 structure channel | scored below a shuffle control | PFA |
| Contact maps as a feature | no signal | PFA |
| Molecular dynamics features | no signal | PFA |
| Stacker / TV-twin learned re-ranker | gained on val, lost on test (0.0083 -> -0.0028) | PFA |
| DoRA / high-capacity LoRA (r=16, all layers) | no better than plain LoRA(q,v, r=8) | PFA |
| Free decoder copy-weight (no retrieval anchor) | underperforms retrieval vote by 0.007-0.015 | PFA |
| Dense local-evidence router over ESM2 residues | loses to frozen mean-pool at EVERY scale (8M->3B) | Ontologue-PK |
| Known-annotation (PK) conditioning fed into the router | actively hurts (removing it: IA 0.320 -> 0.348) | Ontologue-PK |
| Residual head / additive or graph pooling / contrastive loss / hard-negative mining / masking curricula / MCM on-off variants | all failed pre-registered, multi-seed, Holm-corrected gate | Ontologue-PK |
| Within-family discrimination claim (Phase 3) | never beats trivial annotation-depth null | Ontologue-PK |
| NOT-annotation regularizer (Phase 4) | no lift in hard strata | Ontologue-PK |
| Two-expert MoE novelty gate (DIAMOND + neural, fit by pooled loss) | actively hurts — mistrusts retrieval exactly where it has no signal | Ontologue-PK |
| STLE residual-ensemble near-miss wins | evaporate under tighter stats / bigger validation / bigger backbone | Ontologue-PK |
| "N-terminal attention signal" read off raw attention maps | confirmed artifact (positional attention-sink) via residue-swap/deletion controls | Ontologue-PK |
| InterPro2GO as a standalone baseline | loses even to the frequency baseline (0.066 vs 0.288) | Ontologue-PK |

## Trust carefully

- GO-GPT / BioReason-Pro published numbers: ~96% of their test proteins are in
  their own training data. Treat their reported scores as homology
  memorization, not generalization, until re-measured on a repaired,
  deduplicated split.
- SPROF-GO, DeepGOPlus, DeepGO-SE, InterLabelGO+ all measured *worse* than
  this project's own frozen mean-pool baseline on the repaired forecast
  benchmark — "try a stronger published model" was already tried.

## What actually worked (reuse, don't rebuild)

- MMseqs2 / DIAMOND homology-aware, identity-bin-stratified splitting. Catches
  real leakage (an early split was found 49-cluster-leaky and had to be
  repaired). Reuse the method, not the old split files.
- Capacity ladder: 8M -> 35M -> 150M -> 650M -> 3B ESM2, to separate "is this
  the architecture or just the scale."
- `cafaeval` CLI for IA-Fmax scoring instead of ad-hoc metric code.
- Multi-seed + Holm-Bonferroni correction before accepting any win.
- InterPro domain evidence as grounding (+0.013, mostly BP) and for
  cross-run stability.
- Species/taxon embedding as an input feature.
- Hierarchy-constrained decoding (max-constraint / HC-ELO style).
- A simple, non-learned per-identity-bin hard-selection blend of a learned
  model + DIAMOND beat DIAMOND alone (bootstrap-confirmed, Delta=+0.073).
  Lesson: prefer a simple per-stratum rule over a learned blending gate.

## The one discipline missing from every failed track

None of the failed architectures were ever shown to beat a frozen mean-pool
+ TRIV baseline before their authors moved on to the next variant. Every new
model in this repo must be benchmarked against mean-pool and TRIV-3 in the
same run, with the same seeds and identity-bin stratification, before any
claim is written down.
