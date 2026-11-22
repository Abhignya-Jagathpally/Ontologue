# 05 — Architecture & Novelty: Feature Selection, Structure-Function, Signal Peptides, Contact Maps, Clustering

Scope note: every recommendation below is checked against
`research_workspace/GUARDRAILS.md`. Where PFA or Ontologue-PK already ran an
experiment, this note says which guardrail it respects and why a different
design should behave differently — or recommends not re-running it at all.

## 1. Feature extraction/selection from ESM2 embeddings

The project's history contains four independent failures of *learned,
dynamic* selection/combination over residues: a dense local-evidence router
(loses to frozen mean-pool at every scale, 8M→3B), learned 8-slot pooling
(inconclusive), a sparse autoencoder on residue embeddings (never actually
sparse — 371 dense latents), and a learned stacker/re-ranker (gained on val,
lost on test) — 0-for-4 for "let a network learn what to keep," at every
capacity tested (GUARDRAILS.md). The literature supports reading this as a
real pattern: Schmirler, Heinzinger & Rost (2024) show *fine-tuning* (full
or PEFT) reliably beats frozen embeddings across eight protein tasks — but
that adapts backbone weights, a different lever from a bespoke learned gate
on frozen representations, which is specifically what failed here. Wenzel,
Grüner & Strodthoff (2024) separately show attribution signal in fine-tuned
PLMs concentrates in specific heads/layers (aligning with transmembrane
regions, catalytic sites) rather than spreading uniformly — evidence that
*which layer* matters, but an argument for a fixed, inspectable layer, not a
learned selector.

Recommendation: treat feature extraction/selection as **static, not
learned**. Extract mean-pooled embeddings from a small, fixed set of ESM2
layers (not only the final layer), concatenate, then reduce with a
non-learned criterion (variance threshold or PCA/eigenvalue truncation, §5)
rather than a gating network — the same GUARDRAILS lesson ("prefer a simple
per-stratum rule over a learned blending gate") applied to the feature layer.

## 2. Structure-function relationship

The classic motivation for a structure channel is that structure stays
conserved well past the point where sequence identity is undetectable
(Illergård, Ardell & Elofsson, 2009, commonly cited as roughly 3–10x more
conserved than sequence — treat the multiplier cautiously, the qualitative
claim is robust). But this project already ran two structure experiments
and both failed: contact maps as a feature (no signal) and a ProstT5
structure channel (scored *below* a shuffle control) — hard to dismiss as a
methodology bug, since ProstT5 is a purpose-built structure-sequence joint
model, not a hand-rolled extractor.

Three threads suggest *why* a different attempt might behave differently,
each a distinct integration point rather than a repeat of what failed:
**SaProt** (Su et al., ICLR 2024) fuses a Foldseek-derived structure token
with the amino-acid token per residue as a joint discrete vocabulary learned
end-to-end during pretraining — unlike bolting a frozen ProstT5 channel onto
a frozen ESM2 after the fact. **DPFunc** (Wang et al., *Nat. Commun.* 16:70,
2025) routes structure through domain guidance (domain scan + PLM + structure
graph): its domain half is kin to what already works here (InterPro domain
evidence, +0.013, per GUARDRAILS), while its structure-graph half is kin to
what already failed. **PhiGnet** (Jang et al., *Nat. Commun.* 15:6601, 2024)
is structure-*skeptical* by design — predicted structures (e.g.,
low-confidence AlphaFold regions) are unreliable to condition on, so it
builds residue-level activation scores from evolutionary couplings and
residue communities from sequence/MSA data alone.

Given two direct failures already on the books, the responsible move is to
**measure before building again** — the discipline GUARDRAILS says was
missing everywhere else. Concretely: use the already-adopted MMseqs2
infrastructure to build a structure-similarity axis (Foldseek/3Di clustering
or TM-score bins on AlphaFold-DB structures) *orthogonal* to the existing
sequence-identity bins, then ask whether GO-term-set overlap (Jaccard or
IA-weighted) tracks structure similarity better than sequence identity among
low-identity/high-structure-similarity pairs. This costs no training and
reuses existing tooling (`cafaeval`-style GO-set comparison). A weak
correlation is itself the answer — no structure channel, SaProt-style,
DPFunc-style, or otherwise, should be built this phase.

## 3. Signal peptide / subcellular localization as an auxiliary head

GUARDRAILS records an apparent N-terminal/signal-peptide attention pattern as
a confirmed positional artifact (attention-sink), caught only by
residue-swap/deletion controls. The mechanism is documented outside biology
too — attention disproportionately lands on positional anchors regardless of
content (Xiao et al., 2023, "attention sink" in streaming LLMs) — so this is
the generic failure mode of reading biology off raw attention, not a
protein-specific curiosity.

The sound alternative already exists as a proven recipe: **SignalP 6.0**
(Teufel et al., *Nat. Biotechnol.* 40:1023–1025, 2022) is a
protein-language-model encoder feeding a CRF decoder that explicitly labels
each residue into the tripartite n-region/h-region/c-region/cleavage-site
structure, trained on curated labels — never inferring structure from raw
attention. The pipeline should copy this shape: a small supervised
per-residue classifier (CRF or softmax head) over ESM2 residue embeddings,
trained on SignalP-style labels, evaluated with the same control discipline
that caught the earlier artifact — residue-swap, deletion, and
construct-shift controls (does the predicted cleavage site move with a
relocated real signal peptide, or stay anchored to absolute position?). A
head invariant to position when the real signal moves is reading content; if
not, it has reproduced the same artifact under a different name and should
be rejected by the same bar.

## 4. Contact-map / attention supervision — an honest second look

Contact maps as a feature: no signal (PFA). ProstT5 channel: below a
shuffle control (PFA). Candidate reasons the first attempt could have
failed on methodology rather than true absence of signal: (a) **wrong
extraction layer/method** — ESM's own contact-prediction head is a logistic
regression fit on attention from specific layers, not an arbitrary MLP over
pooled embeddings or raw final-layer attention; "no signal" may measure the
extractor, not the information; (b) **dimensionality mismatch** — contact
maps are inherently L×L while this pipeline is built around 1D pooled
vectors, a lossy fit regardless of whether real signal exists; (c) **wrong
evaluation** — no Fmax lift asks structure to survive several steps of
indirection; a cheaper test is whether contact-derived features separate
GO-term clusters at all (tie to §5) before a full fine-tune.

That said, honesty cuts the other way too: ProstT5 scoring *below a shuffle
control* is a strong, not marginal, negative result from a purpose-built
structure model. Combined with contact maps and molecular dynamics both
failing independently (GUARDRAILS), the recommendation is to **drop
structure-as-auxiliary-feature for Phase I**. One thread worth flagging, not
pursuing yet: Magneton ("Greater Than the Sum of Its Parts," ICLR 2026
poster) reports EC-prediction Fmax improving from 0.688 to 0.815 on ESM-C by
fine-tuning on conserved *substructure* classification, with gains
persisting even when global structure is already an input — suggesting
sub-domain motifs, not whole-protein contact maps, may carry residual
signal. Different enough from what failed to be worth the §2 measurement
test before any training investment, but not to be built directly into
Phase I without that gate.

## 5. Clustering/diagnostics: UMAP/t-SNE, NMI/ARI/ASW, eigenvalue analysis

These tools should be used strictly as **sanity checks on the
representation, never as a model component or a biological claim by
themselves** — the attention-artifact finding generalized. Concrete uses:

- Compute UMAP/t-SNE plus NMI, ARI, and average silhouette width (the
  scIB/scGPT-style battery — Cui et al., *Nat. Methods*, 2024) against
  GO-term or Pfam-family labels, **before and after**
  `feature_selection.py`'s static selection, to check whether selection
  helps or hurts label-aligned cluster structure.
- Use PCA eigenvalue spectra on train-split embeddings to pick the
  dimensionality retained via a non-learned knee/elbow criterion — directly
  informing §1's static-selection preference, and a cross-check against the
  SAE failure (no sharp knee near 371 components would explain why that
  autoencoder never found a sparse code).
- Any clustering finding ("GO terms separate better after selection") must
  be cross-validated against the real task metric (Fmax/IA-Fmax with the
  mandatory mean-pool + TRIV-3 baselines) before being written down — never
  standalone, per the project's core discipline lesson.

## 6. Concrete, prioritized recommendations

**`pipeline/feature_selection.py`** — build: fixed-layer mean-pool
extraction across a few ESM2 layers, concatenated; non-learned
variance/PCA-eigenvalue truncation, with retained-k and spectrum printed
every run. Skip: any learned gate, router, slot pooling, or autoencoder as a
first attempt — already 0-for-4 at every scale tested; if revisited, it
must beat the static baseline under matched seeds/stratification first.

**`pipeline/auxiliary_heads.py`** — build: (1) a supervised signal-peptide /
subcellular-localization CRF or per-residue classifier (SignalP-6.0-style)
with residue-swap/shift/shuffle controls in its own evaluation, not just
accuracy; (2) continued InterPro domain evidence as the primary
structural-adjacent signal (already validated, +0.013, mostly BP). Skip:
contact-map reconstruction heads, MD-derived features, ProstT5-style
structure channels, and localization signal read off raw attention — all
guardrailed as no-signal or confirmed artifact. Measure-first: PhiGnet-style
coevolution features and Magneton-style substructure classification, gated
behind the §2 test.

**`pipeline/clustering.py`** — build: UMAP/t-SNE + NMI/ARI/ASW against
GO-term and Pfam-family labels, before vs. after feature selection, plus
eigenvalue spectrum logging, written to the run report as diagnostics only.
Skip: any path where cluster assignment feeds back into model architecture
or loss (pseudo-labeling, routing) — the same shape as the already-failed
router and MoE novelty gate.

## 7. Open questions / risks

- The §2 structure-vs-sequence measurement is unrun; near-zero correlation
  would itself justify dropping *any* structure channel, including Magneton.
- New SignalP-style labels must go through the same MMseqs2
  identity-stratified split used elsewhere — GUARDRAILS documents one
  49-cluster-leaky split already repaired; an external set is a fresh risk.
- NMI/ARI are sensitive to label granularity (GO term vs. slim vs. Pfam
  family); fix and justify it before quoting any §5 number, to avoid
  manufacturing another "looks meaningful, isn't."
- Attention/attribution interpretability (Wenzel et al., 2024-style) must be
  held to the same residue-swap/deletion control bar that caught the
  N-terminal artifact by default, not as an afterthought.
- Feature-selection work should not become a backdoor for added capacity (a
  "selection" module secretly acting as a high-capacity adapter) —
  DoRA/high-capacity LoRA already gained nothing over plain LoRA(q,v,r=8);
  re-litigating that under a new name is the same closed question.

## References

- Cui et al. (2024). scGPT: a foundation model for single-cell multi-omics.
  *Nature Methods*, 21(8), 1470–1480.
- Illergård, Ardell & Elofsson (2009). Structure is three to ten times more
  conserved than sequence. *Proteins*, 77(3), 499–508.
- Jang et al. (2024). PhiGnet — sequence-only evolutionary-coupling/
  residue-community GCN for function prediction. *Nat. Commun.*, 15, 6601.
- Jing et al. (2023). EigenFold: Generative Protein Structure Prediction with
  Diffusion Models. arXiv:2304.02198.
- Lee et al. Retrieval Augmented Protein Language Models for Protein
  Structure Prediction (RAGFold). bioRxiv 10.1101/2024.12.02.626519.
- Schmirler, Heinzinger & Rost (2024). Fine-tuning protein language models
  boosts predictions across diverse tasks. *Nat. Commun.*, 15, 7407.
- Su et al. (2024). SaProt: Protein Language Modeling with Structure-Aware
  Vocabulary. ICLR 2024.
- Teufel et al. (2022). SignalP 6.0 predicts all five types of signal
  peptides using protein language models. *Nat. Biotechnol.*, 40, 1023–1025.
- Vig et al. (2021). BERTology Meets Biology: Interpreting Attention in
  Protein Language Models. ICLR 2021 (arXiv:2006.15222).
- Wang et al. (2025). DPFunc: predicting protein function via domain-guided
  structure information. *Nat. Commun.*, 16, 70.
- Wenzel, Grüner & Strodthoff (2024). Insights Into the Inner Workings of
  Transformer Models for Protein Function Prediction. *Bioinformatics*,
  40(3), btae031 (arXiv:2309.03631).
- Xiao et al. (2023). Efficient Streaming Language Models with Attention
  Sinks. arXiv:2309.17453.
- Zitnik lab (2026). Greater Than the Sum of Its Parts: Building
  Substructure into Protein Encoding Models (Magneton). ICLR 2026 poster,
  arXiv:2512.18114.
- `research_workspace/GUARDRAILS.md` (this repo) — negative results from PFA
  and Ontologue-PK, cited throughout above.
