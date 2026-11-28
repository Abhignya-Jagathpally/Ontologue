# V2 Architecture Review — DOMINO-β

**DOMINO** = **DOM**ain-anchored, **I**nterpretable **N**oisy-**O**R head on frozen ESM2.
**-β** = closed-form **Beta–Bernoulli posterior fusion** with identity-sharpened homology transfer.

Status: design spec only. No code was changed to write this. Date: 2026-11-25.
Reviewer stance: one primary design, every component either (a) reused because it already
won in PFA / Ontologue-PK, or (b) new, with a stated mechanism, a pre-registered stratum where
it must help, and a kill test.

---

## 0. The bar on this exact benchmark (read this first)

PFA (`PFA/cafa6/runs/eval_suite/headline.tsv`) already scored the **same 8,630-protein
BioReason-Pro / GO-GPT temporal test** with official `cafaeval` 1.3.0 (`prop=max`, `norm=cafa`,
CAFA-5 IA, GO 2023-01-01). The scorer reproduced GO-GPT's paper rows, so these numbers are the
real bar. The previous Ontologue-v2 numbers (GO-GPT Fmax ≈ 0.30, macro-AUPR 0.075) are artefacts
of the bugs listed in the brief and must not be used.

| Test, 8,630 proteins | MF Fw | BP Fw | CC Fw | **mean Fw (IA-Fmax)** | mean Fmax |
|---|---|---|---|---|---|
| **Sharpened kNN prior** (DIAMOND, T=5, k=50, aspect-norm, train+val refs) | 0.758 | 0.649 | 0.755 | **0.7206** | 0.763 |
| HiGO-R2 (PFA: kNN + 35M head + learned twin stacker) | 0.738 | 0.658 | 0.758 | 0.7178 | 0.765 |
| GO-GPT ten-sample (released checkpoint) | 0.720 | 0.630 | 0.745 | 0.6984 | 0.761 |
| GO-GPT beam (released checkpoint) | 0.714 | 0.617 | 0.728 | 0.6866 | 0.749 |
| GO-GPT `go_pred` shipped in the test parquet | 0.689 | 0.542 | 0.717 | 0.649 | — |
| *Published:* GO-GPT greedy / 10-sample / BioReason-Pro RL / InterLabelGO+ | | | | 0.65 / 0.67 / 0.66 / 0.63 | 0.76 (GO-GPT) / 0.70 (ILGO+) |
| Neural head alone (HiGO, frozen ESM2-35M) | 0.529 | 0.387 | 0.528 | 0.4815 | 0.579 |

Per-identity-bin per-protein IA-weighted F1 (PFA `identity_bins.tsv`, DIAMOND best train hit):

| bin | n | HiGO-R2 (retrieval-heavy) | GO-GPT ten-sample |
|---|---|---|---|
| no hit | 250 | 0.133 | **0.286** |
| <30% | 79 | 0.335 | **0.352** |
| 30–50% | 694 | 0.341 | **0.375** |
| 50–80% | 1,627 | 0.407 | **0.414** |
| 80–95% | 1,360 | **0.611** | 0.597 |
| 95–99.9% | 2,430 | **0.819** | 0.789 |
| 100% | 2,190 | **0.845** | 0.801 |

**What this means for design.** Homology transfer alone already beats every published number.
A learned stacker on top of it did not add anything that held up on test (−0.0028 vs its own kNN
input). GO-GPT wins every bin below 80% identity: 2,650 proteins, **31% of test**. The headroom
is (i) those 31% and (ii) the *new* terms on homologous proteins (~9.7 per test protein). A
learned gate or stacker cannot reach either of them safely.

> **Data fact that must be re-verified before anything else (load-bearing).** The brief says MMseqs2
> puts 97% of test in `ge80` and 3% in `no_hit`. The old pipeline likewise reported the 30–80 bins
> as "empty". PFA's DIAMOND binning of the *same* test set puts 27% at 30–80% and 3.8% at no-hit/<30%.
> The most likely cause is that `pident` was taken over a short local alignment with no coverage
> requirement, so a 40-residue fragment at 95% inflates the bin. **Use coverage-aware identity:**
> `gid = nident / max(qlen, slen)`, or `pident` with `qcov ≥ 0.8`. Every stratified claim, the hard
> blend and the fusion κ all depend on this. Similarly, "exact-match transfer F = 0.386" sits oddly
> next to PFA's 0.845 per-protein F1 in the 100% bin. That is consistent only if 0.386 was averaged
> over all 8,630 proteins with 16% coverage, so re-check the denominator.

---

## 1. Diagnosis-informed principles

1. **Retrieval is the backbone; the network is the prior, not the judge.** The lessons from both
   repos, taken together: the sharpened kNN prior is 0.72, the neural head alone is 0.48, every *learned* combiner
   (MoE gate, stacker, in-network fusion L4a +0.0016 n.s.) failed or vanished on test, and a
   *non-learned per-stratum rule* won (+0.073). So the combination must be closed-form, with
   ≤ 1 fitted scalar per (aspect × identity bin). It must reduce *exactly* to the neural model
   when there is no homolog and to kNN when homologs are overwhelming.
2. **Static, biologically defined locality instead of learned residue routing.** The failures
   were all learned residue selection: the dense router lost at every scale, slot pooling gave −0.010,
   plain STLE scored 0.377 against mean-pool's 0.402, and per-term entmax pooling tied mean-pool.
   The only point win was *residual* STLE on top of mean-pool. DOMINO keeps the residual-on-mean-pool shape. It replaces learned
   residue routing with **fixed InterPro-span segments** and an **OR (noisy-OR) composition**,
   targeting one measurable defect of mean-pooling: dilution of short functional domains in
   long, multi-domain proteins. Test proteins are longer (median 585 vs 411; p90 1,899 vs 1,049),
   so this defect is larger on test than on train.
3. **Interpretability must be an identity, not an inspection.** Raw attention produced the
   N-terminal attention-sink artefact. DOMINO has **no softmax over residues anywhere**, so there is no sink
   mechanism. Every logit is an exact sum of per-residue terms, through pool–score commutation
   (§2.3). Attributions then satisfy completeness by construction and are tested with
   deletion / shift / enrichment controls.

---

## 2. The model

### 2.1 Notation

- Protein x with length L, ESM2 residue states h_l. T = |vocab| ≈ 27,750 (all terms with ≥1
  positive in train∪val, all three aspects in one vocabulary). Per term: aspect a(t),
  descendant set D(t) ∋ t, parents pa(t), train prior π_t, information accretion IA_t.
- Segments S_1..S_S (S ≤ 24) from InterPro spans plus tiles (§2.5); S_0 = whole protein.
- τ_t ∈ R^2560: frozen GO-text embedding. Use BioReason-Pro's released Qwen3-Embedding-4B
  vectors for 43,248 GO terms (`bioreason-pro-go-embeddings`, 177 MB), which encode name + definition.

### 2.2 Cached vs. online

| Input | Cached (once) | Shape / dtype | Size |
|---|---|---|---|
| Mean-pooled ESM2-3B layers {18,24,30,36}, window-stitched | yes | (N_prot, 4, 2560) fp16 | 142k × 20 KB ≈ **2.9 GB** |
| Per-residue features: uniform mean of the same 4 layers → fixed PCA-512 (fit on 2M train residues) | yes (memmap on `/mnt/storage`) | (Σ L ≈ 76M, 512) fp16 | **≈ 78 GB** (≈ 39 GB at PCA-256 fallback) |
| Segment table: (start, end, IPR ids) per protein | yes | ragged int32 | < 100 MB |
| Taxon id; IPR-id bag | yes | int | trivial |
| DIAMOND top-50 hits vs train∪val (self excluded): bits, pident, qcov, nident, qlen, slen, aln coords | yes (CPU, 128 cores) | parquet | < 1 GB |
| GO text embeddings τ (frozen) | yes | (43,248, 2560) fp16 | 0.2 GB |
| φ(h), segment means, term scores, hazards, MCM, loss | **online** | — | — |

Training runs entirely from cache. The backbone is never in the training loop, which fixes the Wave-5
LoRA OOM class of bug. Each epoch moves ~78 GB through the page cache (251 GB RAM).

### 2.3 Forward pass (batch of B proteins, N = Σ_b L_b residues packed, token budget 32k)

```
(1) global PLM vector    x̄_b = Σ_k softmax(γ)_k · zscore_train(X̄_{b,k})            (B, 2560)   γ ∈ R^4
                         x_g = W_B x̄                                                  (B, 256)
(2) residue map          Φ = W_2 · GELU(W_1 · LN(H) ) ,  dropout 0.1                 (N, 256)   per-residue only
(3) whole-protein pool   φ̄_b = (1/L_b) Σ_{l∈b} Φ_l                                    (B, 256)
(4) segment pool         Ψ_{b,i} = (1/|S_i|) Σ_{l∈S_i} Φ_l + Ē_ipr(b,i)               (B, S, 256), mask M (B, S)
                         (Ē_ipr = mean of learned IPR-id embeddings on that span; 0 for tiles)
(5) term vectors         U = Δ^u + τ P_u                                              (T, 256)
                         V = Δ^w + τ P_w                                              (T, 256)
(6) global logit         z_b = W_c [φ̄_b ; x_g,b ; e_tax(b)]                           (B, 256)   e_tax ∈ R^32
                         g = z V^T + b                                                (B, T)
(7) segment logit        s = Ψ U^T + c ,  s[~M] = −∞                                  (B, S, T)
(8) hazards              λ^0 = softplus(g) ;  λ^i = softplus(s_{:,i,:})               (B, T), (B, S, T)
(9) segment-wise MCM     λ̂^i_t = max_{d∈D(t)} λ^i_d   for i = 0..S                    same shapes
(10) total hazard        Λ̂_t = λ̂^0_t + Σ_{i=1..S} λ̂^i_t ;   P_t = 1 − exp(−Λ̂_t)        (B, T)
```

**Peak memory.** The largest tensor is (B, S, T) = 64 × 24 × 27,750 ≈ 43M elements: 85 MB in bf16,
about 2–3 GB including the MCM backward. The old STLE allocated (B, T, L) = 64 × 27,750 × 1,022 ≈ 1.8G
elements, which was the 54 GiB OOM. **No O(B·T·L) tensor exists at train or eval time.**

### 2.4 The equations, derived

**(D1) Noisy-OR with a logistic leak, from a Poisson event model.** Assume that each segment i
independently emits "function-t events" N_{t,i} ~ Poisson(λ^i_t), that a background/global
channel emits N_{t,0} ~ Poisson(λ^0_t), and that y_t = 1[Σ_i N_{t,i} > 0]. Then

  P(y_t=1) = 1 − exp(−Σ_i λ^i_t).

With λ = softplus(·) and the identity exp(−softplus(x)) = σ(−x), this is exactly

  **P_t = 1 − σ(−g_t) · Π_{i≥1} σ(−s_{t,i}).**

That is noisy-OR with a leak (Pearl 1988; Henrion 1989), where the leak is a **logistic
mean-pool probe** (since 1 − σ(−g) = σ(g)). Initialise c_t = −10 (each segment contributes
λ ≈ 4.5e-5) and b_t = logit(π_t). At step 0 DOMINO *is* the logistic mean-pool probe with a
prior-initialised bias. Segments can only **add** positive evidence: a domain argues *for* a
function, and base rates and negative evidence live in the global channel.

**(D2) Why OR, not mean, for multi-domain proteins (the expressivity argument).** For any linear
readout of the mean pool, w^T x̄ = Σ_i (|S_i|/L) w^T x̄_i, the logit is a *length-weighted average*
of segment evidence. Suppose a domain of length ℓ carries t in a protein of length L. Its contribution is
diluted by ℓ/L, so a 60-aa kinase domain in a 2,000-aa protein contributes 3% of the logit. Noisy-OR
gives P_t ≥ max_i P(segment i alone), which is length-invariant. **Pre-registered prediction H1:** the
DOMINO−global-only gain increases monotonically with the dilution factor 1 − max_i |S_i|/L. Concretely, it should be
largest for L > 1,022 and for proteins with ≥ 2 InterPro domains, and ≈ 0 for single-domain
proteins shorter than 400 aa. An aggregate gain that does *not* show this gradient is treated as noise.

**(D3) Pool–score commutation (memory and exact faithfulness).** The pooling is linear and
term-agnostic, and the term readout is linear, so

  s_{t,i} = c_t + u_t^T (1/|S_i|) Σ_{l∈S_i} φ(h_l) = c_t + (1/|S_i|) Σ_{l∈S_i} e_{t,l},  where  e_{t,l} := u_t^T φ(h_l).

Training uses the left side (pool, then score: O(B·S·T)). Explanation uses the right side (score, then
pool: O(K·L) for the K predicted terms of one protein). The two are **the same number**. Per-residue
nonlinearity (φ is an MLP with per-residue LayerNorm) does not break this. Only per-protein normalisation across
residues would, and none is used. g_t decomposes the same way through φ̄; the x_g path decomposes over
residues given the full-dim states, which are recomputed once at explanation time.

**(D4) Segment-wise max-constraint (attribution-consistent hierarchy).** C-HMCNN (Giunchiglia &
Lukasiewicz, NeurIPS 2020) applies MCM to *outputs*. DOMINO applies it to *each segment's hazard*:
λ̂^i_t = max_{d∈D(t)} λ^i_d. Lemma: if t' ∈ D(t), then D(t') ⊆ D(t), so λ̂^i_t ≥ λ̂^i_{t'} for every i.
Hence Λ̂_t ≥ Λ̂_{t'} and P_t ≥ P_{t'}: the output satisfies the true-path rule *and so does every segment's
evidence map*. The region supporting "kinase activity" also supports "catalytic activity". Why max
here and a sum across segments: for nested events (a descendant implies the parent), max is the tight Fréchet lower bound of the union.
Distinct domains are treated as mechanistically separate (the noisy-OR independence assumption). Cost:
D(t)-max is computed by ⌈depth⌉ ≈ 15 rounds of `scatter_reduce(amax)` along the ≈ 55k child→parent
edges on the (B, S+1, ·) tensor. No dense T×T matrix is used (C-HMCNN's dense R would be 770M entries here).

**(D5) Text-anchored, DAG-shrunk term parameters (rare terms, zero-shot).**
u_t = Δ^u_t + P_u τ_t, and v_t = Δ^w_t + P_w τ_t. Δ is regularised by a Gaussian Markov random field on the DAG:

  R_DAG = λ_h Σ_t ‖Δ_t − (1/|pa(t)|) Σ_{p∈pa(t)} Δ_p‖² + λ_0 Σ_{roots} ‖Δ_t‖²,

which is recursive hierarchical shrinkage (Gopal & Yang, KDD 2013). Terms with many positives escape
the prior. Rare terms collapse onto their parents' mean plus their text projection. A term with **zero**
positives has a posterior-mean Δ equal to its parents' mean, so any GO term with a text embedding can be
scored zero-shot (§9). This is a fixed quadratic penalty with no message passing in the forward pass,
so it is not the failed "GAT refining term queries".

**(D6) Taxon** is a 32-d embedding (organisms with ≥ 30 train proteins, else UNK) with 10% UNK-dropout,
fed into the global channel only. It is reused because it worked before.

### 2.5 Segment construction (deterministic, no learning)

1. Parse `interpro_location` → spans. Drop spans with |span| < 20 aa or > 0.9 L. Whole-protein
   "family" entries go to the IPR bag, which enters the global channel through Ē_ipr of S_0.
2. Merge spans with IoU > 0.8 (union of IPR ids). Nesting is allowed, because segments may overlap.
3. Cover every residue not in a kept span with **tiles** of ≤ 128 aa. These capture linkers, signal
   peptides, TM helices and disordered tails, which InterPro often misses.
4. Cap at S = 24. Rank spans by specificity (shortest first), then fill with tiles. Proteins with no InterPro
   (17% of test) get tiles only, with tile size max(128, ⌈L/24⌉).
5. IPR-id embedding vocabulary: ids with ≥ 10 train occurrences (≈ 15k), else UNK.

### 2.6 Parameter count

| Block | Params |
|---|---|
| W_B (2560→256), layer-mix γ | 0.66 M |
| φ: LN + 512→1024→256 | 0.79 M |
| W_c (544→256) | 0.14 M |
| P_u, P_w (2560→256 each) | 1.31 M |
| Δ^u, Δ^w (27,750 × 256 each) | 14.2 M |
| biases b, c | 0.06 M |
| IPR embeddings (~15k × 256), taxon (~500 × 32) | 3.86 M |
| **Total DOMINO head** | **≈ 21 M** (0.7% of ESM2-3B, and *smaller* than the 71 M-param full-rank mean-pool linear probe on 2560-d) |

### 2.7 What is new versus prior work (bib.txt), stated precisely

| Prior work | What they do | What DOMINO does differently |
|---|---|---|
| PFresGO, HiGO (PFA), STLE | Term-specific attention over residues, O(T·L) | No per-term residue attention. Pool–score commutation gives term-specific *residue* evidence e_{t,l} at O(K·L), only at explanation time |
| DPFunc | Domains as *queries* in learned attention over a structure graph | Domains as fixed *instances*; noisy-OR across them; no structure, no learned attention |
| MIL noisy-OR (Maron & Lozano-Pérez 1998; MILBoost), SDN2GO / MkAtt-SDN2GO, dcGO | Domain-level scores aggregated to protein | (i) a logistic *leak* equal to the mean-pool probe, so the model is residual-at-init and nests the strongest baseline; (ii) exact per-residue attribution via commutation; (iii) segment-wise MCM, so the hierarchy holds *on the explanations* |
| C-HMCNN | MCM/MCLoss on outputs | Same constraint lifted to per-segment hazards (D4) |
| ProtNote, ProTranslator, TransFew, STAR-GO, S2DA-GO, ProtGO | Text label embeddings as classifier weights or cross-attention | Text as a *prior mean* plus DAG-GMRF shrinkage; zero-shot through the MRF posterior; no label cross-attention |
| DeepGOPlus, InterLabelGO+, SPROF-GO, NetGO3, ProtBoost, GOBoost | Fixed α blend, identity-weighted blend, label diffusion, learned LTR/GBDT ensembles | Closed-form Beta–Bernoulli posterior with the **network as the prior** and homologs as pseudo-observations; 15 scalars; exact reduction to the network at no-hit (§4) |
| GO-GPT / BioReason-Pro | Autoregressive generation, 3B decoder | Discriminative 21M head plus retrieval; probabilistic outputs, so AUPR/AUC/Smin are well-defined |

The novelty claim is the *combination*: a Poisson-MIL leak model that nests mean-pool, pool–score commutation,
attribution-consistent hierarchy, and the Beta fusion. It is **not** "noisy-OR over domains" on its own, which is prior art.

### 2.8 GUARDRAILS cross-check

| GUARDRAILS failure | Repeated? | Why a different outcome is expected |
|---|---|---|
| Dense residue router (loses to MP 8M→3B) | No | No router and no learned residue selection. Segments come from InterPro, and the model starts as the MP probe |
| Learned slot pooling (−0.010) | No | Slots are fixed biological spans, not learned |
| STLE plain / residual near-miss that evaporated | Partly the same *shape* (residual on MP) | Mechanism changed: no per-term top-k, OR-composition instead of additive logit. H1 gives a stratum prediction that must hold, otherwise the gain counts as noise. Gated by A0 at 3–5 seeds with Holm |
| Two-expert MoE gate (mistrusts retrieval where it has no signal) | No | No gate. Fusion weight m/(m+κ) is 0 when there are no hits *by construction* |
| Stacker / TV-twin re-ranker (val gain, test loss) | No | 15 scalars, fitted on test-like val. Nested candidates (kNN-only, NN-only, hard-select) are in the grid |
| GO-graph GAT refining queries | No | A fixed quadratic DAG penalty, no message passing |
| Contrastive / hard-neg / masking curricula / MCM on-off variants | No | None used. MCM is kept because it is the one ablation that survived in PFA (O10) |
| DoRA / high-capacity LoRA | No | Frozen backbone. LoRA appears only as an optional 650M arm (§5) |
| Free decoder copy-weight without retrieval anchor | No | Retrieval is the anchor |
| N-terminal attention-sink | Mechanism removed | No residue softmax. Shift / swap controls in §6 |
| InterPro2GO standalone | No | IPR spans and ids are *inputs*. The InterPro2GO mapping table is never used for prediction |
| ProstT5 / contact maps / MD / SAE / ortholog channel | No | Not used |

---

## 3. Training objective

**Open-world masking.** A protein contributes loss only on aspects in which it has ≥ 1 annotation
(train: BP 64%, MF 58%, CC 68%). An unannotated aspect means *unknown*, not *negative*. This
matches how CAFA scores proteins.

**Loss (per protein, over terms t in its annotated aspects):**

  ℓ = Σ_t ω_t [ β_t y_t · (−log(1 − e^{−Λ̂⁺_t})) + (1 − y_t) · Λ̂_t ] / Σ_t ω_t  +  R_DAG  +  wd

- Λ̂⁺_t is the MCLoss positive branch (C-HMCNN): the segment-wise max is taken only over *positive*
  descendants (λ^i_d · y_d). Λ̂_t is the normal MCM hazard. Note −log(1−P) = Λ̂ exactly, so the negative
  loss is **linear in hazard** (no saturation). The positive term uses `log(-expm1(-Λ))`.
- **ω_t = 1 + min(IA_t, 5)** is applied symmetrically to positives and negatives of term t. Because per-term symmetric
  weights leave the per-term Bayes-optimal p unchanged, this aligns training with IA-Fmax/Smin
  **without** miscalibrating.
- **β_t = clip(√(π_med / π_t), 1, 10)** is a positive-only up-weight (sqrt inverse frequency;
  **always ≥ 1**, which fixes the old inverted pos_weight < 1 bug). It shifts the optimum to odds·β_t, which is
  **inverted exactly at inference**: p = p′ / (β_t − (β_t − 1) p′). This is logit-adjusted training
  (Menon et al., ICLR 2021, τ = ½) with calibrated outputs restored. Lemma: β_t is non-increasing in train frequency,
  and n_parent ≥ n_child under true-path propagation. f_β(p′) is increasing in p′ and decreasing in β, so the inversion
  **preserves hierarchy consistency**.
- **Prior-initialised biases** (b_t = logit π_t) remove the initial flood of negative gradient,
  as in Focal-loss prior init.
- Per-term ranking metrics (macro AUPR / AUC) are invariant to the per-term inversion. Only micro metrics
  and Fmax/Smin depend on calibration, which is why a proper scoring rule is kept. ASL/focal appear only as ablation A5.

**Heads:** one shared head over all three aspects (one vocabulary, shared φ). κ and Fmax thresholds are
per aspect.

**Hyperparameters (fixed a priori; only λ_h is tuned).**

| | |
|---|---|
| Optimiser | AdamW, β = (0.9, 0.98), lr 1e-3 (Δ, b, c: 2e-3), wd 0.01 on W/P/φ and 0 on Δ (R_DAG regularises it) |
| Schedule | 3% linear warm-up, cosine to 0; **8 epochs**; EMA of weights (0.999) used for eval |
| Batch | token budget 32k residues (≈ 64 proteins), length-bucketed; bf16 autocast, fp32 master; grad-clip 1.0 |
| Regularisation | dropout 0.1 in φ; taxon UNK-dropout 0.1; λ_h ∈ {1e-4, 1e-3, 1e-2} chosen on test-like val; λ_0 = 1e-4 |
| Selection | early-stop epoch by **test-like val IA-Fmax of the *fused* output** (§4), never random val |
| Seeds | 3 for the main and decisive arms (5 if budget allows); seeds are reported, and claims use the seed-ensemble plus per-seed sign agreement |

**Validation must be test-like.** In PFA, GO-GPT's random validation ranked homology-related choices
in *reverse* (Spearman −0.54 against test). Port PFA's **TV v2** (`PFA/cafa6/data/proc_gogpt_tv2`:
`cells.parquet`, `identity.parquet`, `gt_tv.tsv`, DIAMOND hits; 7,566 proteins, dated plus
duplicate-accession strata). Cells (organism group × identity bin × same-organism best hit) are
re-weighted to test shares using test *sequences only*. Train the head on train minus the TV proteins. If that
provenance cannot be re-verified, rebuild with the rule recorded in `runs/knn_sharp/chosen_v2.json`.

---

## 4. Inference and fusion with homology: the Beta–Bernoulli posterior

**Homology vote** (PFA's chosen `T5_k50_g0_na`, reused untouched to avoid a forking path).
For aspect a, N_a(x) is the top-50 DIAMOND hits (`--more-sensitive`, e ≤ 1e-3) among train∪val references
annotated in a, with self excluded.

  ŵ_j = bits_j · exp((bits_j − bits_max)/5),   v_t = Σ_{j∈N_a} ŵ_j y_{jt} / Σ_{j∈N_a} ŵ_j.

**Evidence mass** (how many effective observations the neighbours are worth):

  m_a(x) = Σ_{j∈N_a} exp(−(100 − gid_j)/10),   gid = 100·nident / max(qlen, slen).

A 100% full-length homolog counts as 1, a 90% one as 0.37, and a 50% one as 0.007.

**Posterior.** Treat the protein's propensity θ_t ~ Beta(κ p^nn_t, κ(1 − p^nn_t)), with the network as
the prior, and the neighbours as m exchangeable weighted Bernoulli draws with mean v_t. Then

  **p_t = (m · v_t + κ_{a,b} · p^nn_t) / (m + κ_{a,b})**,   b = identity bin of x.

Properties, all exact:
1. **No hits** (m = 0): p = p^nn. The MoE-gate failure mode cannot occur.
2. **Strong homologs** (m ≫ κ): p → v_t, the 0.72 kNN prior.
3. **New terms** (v_t = 0): p = κ p^nn/(m + κ) > 0, so the network can still surface the ~9.7 new
   terms per protein, attenuated by the amount of homology evidence. This is why a product of experts is **not** used:
   log-odds additivity sends v_t = 0 to −∞ and deletes exactly that headroom. The conditional-independence
   assumption it needs is also false here, because both experts read the same sequence.
4. **Hierarchy preserved:** v (a mix of propagated label sets) and p^nn (MCM) are each
   consistent, and the mixing weight m/(m + κ) does not depend on t, so p_parent ≥ p_child.
5. **Nests the GUARDRAILS winner:** κ_{a,b} ∈ {0 (kNN only), ∞ (net only)} per bin *is* the hard
   per-bin selection blend.
6. **Fitted parameters:** κ_{a,b} for 3 aspects × 5 bins {no-hit+<30, 30–50, 50–80, 80–95, ≥95},
   on the grid {0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, ∞}. Coordinate ascent on test-like val IA-Fmax per
   aspect. **15 scalars total.**
7. **Calibrated input:** p^nn is the β-inverted output (§3). Calibrated probabilities make a
   single global threshold close to F-optimal (plug-in argument, Koyejo et al. NeurIPS 2014).

Thresholds: Fmax and Smin are threshold-maximised over the test set by definition (cafaeval). MCC and accuracy use the
threshold chosen on **test-like val** per aspect. The oracle-τ version is reported separately.

---

## 5. Backbone and cache plan

**Choice: frozen ESM2-3B (`esm2_t36_3B_UR50D`, cached locally), mean-pools of layers
{18, 24, 30, 36} with a learned 4-scalar mix; residues = fixed uniform mean of the same layers → PCA-512.**
Evidence: in PFA the 3B layer-mix gave +0.039 over 35M head-alone, with near-uniform learned weights
(0.28/0.28/0.23/0.22) over middle-to-late blocks. In Ontologue-PK, ESM2-3B mean-of-3 layers scored 0.445 against
650M single-layer 0.403. Intermediate layers carry more transferable information (Skean et al., ICML 2025).
The layer set is fixed a priori (static selection, as `05_architecture_novelty.md` §1 recommends).

**Windowing.** Use 1,022-residue windows with stride 511. Per-residue states are blended in the overlaps with linear-ramp
weights (avoids edge effects), and mean-pool = mean over the stitched residues. No truncation for any protein.
Train 10.6% and test ~30% exceed 1,022 aa.

**Compute budget (H100 NVL, bf16 SDPA, length-bucketed, no flash-attn):**

| Step | GPU-h |
|---|---|
| ESM2-3B extraction, ~84M tokens incl. overlap (PFA measured ~0.8 h per 3B pass) | 1.0–1.3 |
| ESM2-650M and 35M (capacity ladder) | 0.3 |
| DIAMOND train∪val∪test (CPU, 128 cores) | 0 |
| Go/no-go (§8) | 0.5 |
| DOMINO-3B, 3 seeds × 8 epochs (~3 min/epoch from cache) | 1.2 |
| Mean-pool linear (and global-only A0), 3 seeds each | 1.2 |
| Fusion fit + all eval (CPU) | 0 |
| **Core pipeline** | **≈ 4.5–5** |
| Screening ablations A1–A5 (1 seed; promote to 3 only if \|Δ\| ≥ 0.005) + ladder A7 | +3.5–4.5 |
| **Full suite** | **≈ 8.5–9.5** |

**Storage:** 3B cache ≈ 81 GB, 650M ≈ 80 GB, 35M ≈ 73 GB, all on `/mnt/storage` (3.9 TB free).
Load one backbone's cache into page cache at a time. Ablations are minutes per epoch.

**Fine-tuning decision (guide stage 4).** Frozen-feature transfer plus a head. PFA measured LoRA-35M as not helping
the fused pipeline (C1 − C0 = −0.0055 against a +0.01 rule), DoRA no better than LoRA, and LoRA-3B at 2.4 GPU-h per epoch.
**Optional arm only:** LoRA(q,v, r=8) on 650M, run only if the core passes and ≥ 3 GPU-h remain.

---

## 6. Per-residue interpretability readout and faithfulness controls

**Readout for protein x and a predicted term t** (top-K = 50 terms, computed on demand):

- **Segment table:** the share of hazard from each segment, Λ̂^i_t / Λ̂_t, labelled with its IPR ids and
  coordinates, plus the global share. Example: *"IPR000719 Protein kinase domain, res 25–280: 78% of hazard
  for GO:0004672"*. Under segment-wise MCM, a parent term's segment i uses the argmax descendant
  d*(i). The map shows what the model actually computed.
- **Residue map (exact, closed form).** Hazard is a 1-D function of an additive score, so Integrated
  Gradients from the "no residue evidence" baseline (s = c_t, g = g⁰) has a closed form and needs no sampling:

  A_{t,l} = Σ_{i∋l} [(λ̂^i_t − softplus(c_t)) / (s_{d*,i} − c_{d*})] · e_{d*,l}/|S_i|
          + [(softplus(g_t) − softplus(g⁰_t)) / (g_t − g⁰_t)] · v_t^T ∂z/∂φ̄ · φ(h_l)/L,

  with **completeness** Σ_l A_{t,l} = Λ̂_t − Λ̂⁰_t, holding to float precision. Signed; display the positive part.
- **Homology support map** (for the m/(m+κ) share): for each residue, Σ_j ŵ_j y_{jt} over neighbours
  whose DIAMOND alignment covers that residue. This is also exact, and shows which residues are covered by
  homologs that carry t.

**Faithfulness controls (all pre-registered; a map family is reported only if it passes):**

1. **Completeness check:** |Σ_l A − ΔΛ| < 1e-4 on all test proteins (unit test).
2. **Feature-space deletion/insertion (cheap, all test):** remove the top-q% attributed residues from
   the cache (q = 5, 10, 20), recompute, and compute AOPC. Compare against random-q% and
   **position-matched** deletion (same relative positions taken from a different protein's map). Pass: top-q drop ≥ 2×
   random, Wilcoxon p < 0.01.
3. **Sequence-space deletion (300 proteins, ESM recomputed):** alanine-scan or delete the top span against a
   same-length random span. The model's ΔP_t must agree in sign with the feature-space test in ≥ 80% of cases.
4. **Attention-sink / position controls (the GUARDRAILS artefact):** (a) circularly permute
   the sequence by L/2; (b) swap the N-terminal 50 aa with an internal 50 aa block. Maps must move with the
   content (rank correlation of re-aligned maps ≥ 0.7), and the fraction of attribution mass in the N-terminal 5% must be
   ≤ its share under a uniform null unless a signal peptide is annotated.
5. **Ground-truth enrichment that is not circular.** Segments are built from InterPro, so InterPro-span enrichment
   alone is partly by construction. Use (a) BioLiP / UniProt binding and active sites for MF terms (DNA
   binding GO:0003677, ATP binding GO:0005524, catalytic activity), the same protocol GO-GPT used on 63 BioLiP
   proteins; (b) the residue-level GO benchmark datasets of "Semi-supervised retrieval of
   functional residues…" (Bioinformatics 2026, 8 datasets); (c) InterPro enrichment **only within
   tiles-only proteins** (no IPR input) and **within-segment** residue ranking. Metric: residue AUROC and
   precision@k against random, plus PSSM-entropy baselines.
6. **Model-randomisation sanity check** (Adebayo et al., NeurIPS 2018): re-initialise U. Maps must decorrelate
   (Spearman < 0.2).

---

## 7. Ablations and evaluation protocol

**Arms on identical inputs, splits and seeds** (GUARDRAILS' standing discipline):
TRIV-3; Naive frequency; **mean-pool linear** (3B 4-layer, full-rank, same loss); DIAMOND bitscore kNN
(DeepGOPlus DiamondScore); **sharpened kNN** (PFA T5_k50); **hard per-bin selection blend** (MP vs kNN);
GO-GPT `go_pred` (binary); GO-GPT ten-sample (PFA's prediction file, if retained); HiGO-R2 (PFA file, as
an external reference); **DOMINO**; **DOMINO-β**. BioReason-Pro, InterLabelGO+ and other paper numbers are
**literature-only rows**, labelled as such.

**Ablations (minimal, decisive):**

| ID | Change | Question | Seeds |
|---|---|---|---|
| **A0** | Segments off (global logistic channel only) | Does noisy-OR over segments add anything? **The core claim** | 3–5 |
| A1 | Tiles only (InterPro spans ignored) | Is it InterPro anchoring, or just multi-instance? | 1→3 |
| A2 | No IPR-id embeddings (spans kept) | Localised domain identity vs residue content | 1→3 |
| A3 | Output-only MCM (standard C-HMCNN) | Accuracy cost of attribution-consistent hierarchy (expect ≈ 0) | 1→3 |
| A4 | No text anchors and no R_DAG (free Δ + wd) | Rare-term macro-AUPR, zero-shot | 1→3 |
| A5 | β_t off; ASL (γ−=2, m=0.05) instead | Imbalance handling vs calibration | 1→3 |
| **A6** | Fusion: Beta posterior vs PoE log-odds vs hard per-bin vs fixed-α linear | Is the closed-form posterior the right combiner? (CPU only) | all seeds |
| **A7** | Backbone 35M / 650M / 3B (same head) | Architecture vs scale (GUARDRAILS ladder) | 3 |

**Metrics, per aspect (MFO/BPO/CCO) and mean.** Fmax; IA-weighted Fmax; IA-weighted Smin
(cafaeval); AUPR-micro (protein-term pairs, proteins annotated in that aspect); AUPR-macro and AUC-macro (per term,
terms with ≥ 5 test positives, plus ≥ 1 as a secondary); MCC (micro, at the val-chosen τ); **example-based (Jaccard)
accuracy** at the val τ; coverage. GO-GPT's binary or ten-level outputs make ranking metrics degenerate (ties).
Report this, and use ten-sample frequencies for its AUPR/AUC so the comparison is fair.

**Harness check first:** re-score the shipped `go_pred` and require 0.649 ± 0.005 mean Fw
(MF 0.689 / BP 0.542 / CC 0.717). If that fails, no other number may be written down.

**Strata (all pre-registered):**
- Identity bins, coverage-aware, 7 PFA bins.
- Organism group: human, mouse, rat, fly, Arabidopsis, zebrafish, other.
- **Length:** ≤ 400, 400–1,022, > 1,022.
- **Number of InterPro domains:** 0, 1, 2–3, ≥ 4.
- **Novelty subsets:** 1,380 exact-sequence matches; 760 same-ID proteins (also scored **new-terms-only**, CAFA
  partial-knowledge style); and the novel-sequence remainder.
- **Term-frequency buckets** (train positives 1–10, 11–100, 101–1k, > 1k) for macro AUPR/AUC and term-centric Fmax.

**Statistics:**
- Paired protein bootstrap with 1,000 replicates (stratified by identity bin), reporting the 95% CI on Δ. Seed-ensembled
  probabilities for the neural arms (the MP baseline is ensembled too), plus per-seed sign agreement.
- **Primary family (Holm–Bonferroni, α = 0.05):** DOMINO-β vs {sharpened kNN, hard blend, GO-GPT ten-sample, MP}
  × 3 aspects on IA-Fmax = 12 tests. Secondary metrics and strata use BH-FDR and are reported as such.
- PFA's noise yardsticks: seed sd 0.004–0.006, and a paired-CI half-width of ~0.003 on test-like val. Any single-seed
  Δ < 0.005 is uninterpretable.
- **Test looks are capped at 2 and pre-registered** in `research_workspace/test_looks.md`.

**Mapping to the 7-stage fine-tuning lifecycle (arXiv 2408.13296):**

| Stage | DOMINO-β |
|---|---|
| 1 Data preparation | HF load; dedup by (id, sequence); verify true-path propagation; open-world aspect masks; coverage-aware identity bins; TV v2 test-like split; InterPro → segments; imbalance stats (π_t, IA_t, β_t) |
| 2 Model initialisation | Frozen ESM2-3B; head initialised *as* the mean-pool logistic probe (b = logit π, c = −10); text-anchored U, V |
| 3 Training setup | Cached features, AdamW + cosine, bf16, EMA, token-budget batching, seeds; print statements at every data change (goal.md) |
| 4 Partial/full fine-tuning | Feature-based transfer (frozen) plus a 21M head. PEFT (LoRA/DoRA) considered and rejected on measured evidence; optional 650M LoRA arm. Quantisation: bf16 extraction; post-training int8 for serving only. Pruning: not needed, since the head is smaller than the linear probe. RLHF/DPO and instruction tuning do not apply to a discriminative head and are not claimed |
| 5 Evaluation and validation | cafaeval, the full metric suite, strata, bootstrap, Holm, test-look cap |
| 6 Deployment | Per query: ESM2-3B forward + DIAMOND + head (~42 MB fp16) + closed-form fusion. Outputs: terms, probabilities, segment table, residue map, homology map |
| 7 Monitoring | Drift in identity-bin mix and organism mix; calibration by length and organism; GO release re-propagation; OOV-term rate; periodic re-fit of the 15 κ on fresh dated annotations |

---

## 8. Risks, falsifiers and the small-sample go/no-go

**Risks and what would falsify the design:**

| Risk | Falsifier | Fallback |
|---|---|---|
| R1. Noisy-OR segments tie mean-pool (as per-term pooling and STLE did) | A0 Δ < 0.005 at 3 seeds, **or** the gain is not monotone in dilution (H1) | Ship the global logistic + Beta fusion. The fusion novelty and the faithful global decomposition still stand. Report the segment channel as a negative result |
| R2. Fusion adds nothing over kNN (cf. PFA L4a +0.0016) | DOMINO-β − kNN < 0.003 on test-like val, CI includes 0 | Report κ per bin. If κ = 0 is chosen for every ≥ 50% bin, the honest claim is limited to < 50% bins |
| R3. Test-like val does not track test | Sign of the TV v2 Δ disagrees with the single pre-registered test look | Rebuild TV with more 50–80% proteins (PFA: 4% on TV vs 19% on test) |
| R4. Identity-bin definition is wrong (the 97%-ge80 discrepancy) | Coverage-aware bins do not reproduce PFA's counts (±5%) | Fix before any stratified number |
| R5. Noisy-OR cardinality bias (many weak tiles add up) | Reliability curve shows P over-predicted for L > 1,022 or S ≥ 16 | Cap the tile count, or the A0-style "max-hazard" variant (Σ_i → max_i) |
| R6. The no-hit bin stays below GO-GPT (0.286) | 3B DOMINO per-protein IA-F1 at no-hit < 0.286 | State plainly that GO-GPT's 3B decoder wins at no-hit, and claim wins only where they hold |
| R7. InterPro carries post-hoc curation signal | A2/A1 gain concentrated in same-ID / exact-match proteins | Report InterPro arms on the novel-sequence subset only |

**Go/no-go (≤ 1.5 GPU-h, run before the full pipeline):**

| Step | What | Expect (from PFA/PK) | No-go action |
|---|---|---|---|
| G0 | cafaeval harness on shipped `go_pred` | mean Fw 0.649 ± 0.005 | Fix the evaluator |
| G1 | Sharpened kNN (train∪val refs) on test; coverage-aware bins | mean Fw 0.7206 ± 0.003 (MF .758 / BP .649 / CC .755); bins ≈ 250/79/694/1627/1360/2430/2190 | Fix DIAMOND ids or bins |
| G2 | ESM2-650M cache for a 20k train subset + TV v2 + test (~15 min); MP, A0, DOMINO, 2 seeds × 5 epochs | head-alone test-like IA-Fmax ≈ 0.42–0.50; DOMINO ≥ MP | Debug the head |
| G3 | DOMINO − A0 | ≥ +0.005 for both seeds; larger for L > 1,022 or ≥ 2 domains | Fall back to R1 |
| G4 | DOMINO-β − kNN on test-like val | ≥ +0.004, CI > 0; κ is finite in < 50% bins | Fall back to R2 |
| G5 | Faithfulness quick check (200 proteins) | completeness < 1e-4; top-10% deletion ≥ 2× random | Do not ship maps |

**Honest expectations on the final test look (3B, 3 seeds):**
- DOMINO alone: mean Fw ≈ 0.50–0.56.
- **DOMINO-β:** mean Fw ≈ 0.728–0.740 (kNN 0.7206; GO-GPT ten-sample 0.6984; published GO-GPT 0.65–0.67 and BioReason-Pro RL 0.66).
- Unweighted Fmax ≈ 0.77–0.78 (GO-GPT 0.761). Lower Smin than all arms.
- Macro AUPR/AUC far above GO-GPT, but flagged as tie-inflated for the binary baseline.
- Per-bin, the target is to match or beat GO-GPT in **every** bin. The < 50% bins are the ones at risk.
- **Not achievable:** "beats SOTA by a wide margin". The realistic claim is a CI-clear +0.007–0.02 over the best
  retrieval system, concentrated in < 80% identity and in new terms, plus faithful residue maps at no
  accuracy cost.

---

## 9. Optional additions (more unique, expected ≥ neutral on accuracy)

1. **Zero-shot GO extension.** Score all 43,248 text-embedded terms (Δ = parent mean from D5). MCM keeps
   them consistent. PFA measured out-of-vocabulary terms as worth 0.010–0.014 when retrieval covers the full ontology.
   Evaluate on terms with 0 train positives only.
2. **Homology alignment-coverage maps** (§6) fused with DOMINO residue maps. This gives one per-residue explanation for the
   *fused* probability, split exactly by m/(m+κ).
3. **Candidate-term restriction at explanation time only** (top-K from the fused output). Training never
   needs it, because of commutation.
4. **Domain-architecture readout.** The segment table per predicted term is a learned, auditable
   "domain → GO" association (a dcGO-style table learned end-to-end). Export it for curator review.
5. **ProtT5-XL as an extra ladder rung.** It was the best single PLM in Ontologue-PK (0.459), at ~1 GPU-h of extraction.
   Use it only as A7′, never silently swapped in.

**Explicitly excluded:** GO-GPT `go_pred` as an input feature (it exists only for test proteins and
is circular), structure channels, learned gates or stackers, and contrastive objectives.
