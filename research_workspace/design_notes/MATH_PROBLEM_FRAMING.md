# Mathematical problem framing → biological granularity → component scrutiny

**Date:** 2026-11-26  
**Binding with:** `LITERATURE_PRIORITY_FRAMEWORK.md` (ranking law), GUARDRAILS, goal.md Phase I.

This document (1) states the prediction problem formally, (2) decomposes it to a granularity that is biologically defensible, (3) critically scores every live / in-house component, (4) names **substitutes** when another named algorithm is better justified.

---

## 1. Formal problem

### 1.1 Objects

- Amino-acid sequence \(s = (a_1,\ldots,a_L),\ a_i \in \mathcal{A}\) (20 AA + specials).
- Gene Ontology DAG \(\mathcal{G}=(V,E)\) with namespaces \(\{\mathrm{MF},\mathrm{BP},\mathrm{CC}\}\).
- True-path rule: if \(t\) is annotated then all ancestors \(\mathrm{anc}(t)\) are annotated.
- Information accretion (Clark & Radivojac):  
  \(\mathrm{IA}(t)=-\log_2 P\!\big(t \mid \mathrm{Pa}(t)\big)\).

### 1.2 Supervised multi-label task (per namespace \(n\))

Given train set \(\mathcal{D}=\{(s_i, y_i)\}_{i=1}^N\) with  
\(y_i \in \{0,1\}^{T_n}\) already true-path closed,

learn a scorer \(f_\theta\) producing \(\hat p(s) \in [0,1]^{T_n}\) maximizing expected **IA-weighted Fmax** under CAFA protocol (prop=\(\max\), norm=cafa):

\[
F_\tau
  = \frac{2\,\mathrm{pr}_\tau\,\mathrm{rc}_\tau}{\mathrm{pr}_\tau+\mathrm{rc}_\tau},\quad
F_{\max}=\max_{\tau\in[0,1]} F_\tau,
\]

with precision/recall IA-weighted over proteins that have ≥1 predicted / true term (cafaeval discipline).

**Claim metric (Phase I):**  
\(\overline{F}_{\mathrm{IA}} = \tfrac13\sum_{n\in\{\mathrm{MF},\mathrm{BP},\mathrm{CC}\}} F_{\max}^{\mathrm{IA}}(n)\).

### 1.3 Latent generative view (biology → math)

Function is not a bag of residue tokens. A workable decomposition:

\[
\begin{aligned}
H &= \Phi_{\mathrm{PLM}}(s) && \text{evolutionary / structural latent (ESM)}\\
\mathcal{N}(s) &= \mathrm{Search}(s;\mathcal{D}_{\mathrm{ref}}) && \text{homologues (shared ancestry)}\\
p_{\mathrm{hom}}(t\mid s) &= \mathrm{Aggregate}\big(\{y_j: j\in\mathcal{N}(s)\}; w_{sj}\big)\\
d(s) &= \text{domains / sites / taxon} && \text{biochem modules, species context}\\
e_t &= \Psi_{\mathrm{text/graph}}(t) && \text{GO meaning (def + DAG)}\\
\hat p(t\mid s) &= \mathcal{C}\big( p_{\mathrm{hom}},\; g_\theta(H,e_t,d),\; \mathrm{id}(s)\big)
\end{aligned}
\]

where \(\mathcal{C}\) is a **composition / fusion** operator (not necessarily a neural gate).

This matches how biologists annotate: **homology transfer** when close relatives exist; else **sequence motifs / domains / localization / process knowledge**; always **respect GO hierarchy**; prefer specific terms when evidence supports (IA).

### 1.4 Distribution shift (empirical constraint)

Train mass ≈ Swiss-Prot curated; test mass ≈ TrEMBL/A0A. Formally,

\[
P_{\mathrm{test}}(s,y) \neq P_{\mathrm{train}}(s,y),
\]

especially on sequence novelty and annotation depth. Any \(f_\theta\) that only memorizes Swiss-Prot text/lit will fail gap **B**. Homology + sequence PLM + ontology-semantic labels are the robust levers; curated-lit-only arms are conditional.

---

## 2. Optimal granularity (biologically backed)

Do **not** model “one giant GO multi-label” without structure. Decompose as:

| Level | Symbol | Biological rationale | Math object |
|---|---|---|---|
| **L0** Namespace | MF / BP / CC | Orthogonal aspects of function | Separate \(T_n\), separate \(F_{\max}\) then mean |
| **L1** Homology stratum | identity bins / \(\overline{\mathrm{ID}}\) | Orthologs/paralogs transfer function reliably above ~30–40% ID; near-ID ≈ annotation copy (Rost homology bar; CAFA BLAST baseline) | \(p_{\mathrm{hom}}\), fusion weight \(w(\overline{\mathrm{ID}})\) |
| **L2** Domain / site | InterPro, ACT_SITE, BINDING | Catalysis & binding localize to domains/sites, not whole-chain mean (Orengo FunFams; DPFunc domain attention; Magneton substructures) | \(d(s)\), optional ectended aux |
| **L3** Residue evidence | per-term attention over \(H\) | Different GO terms “read” different sequence regions (Wenzel attribution; SignalP-style local labels) | \(\alpha_t=\mathrm{softmax}(q_t K^\top/\sqrt d)\) |
| **L4** Term semantics | name, definition, DAG | Related terms share meaning; new GO terms need text/graph (ProtNote, STAR-GO, BioTranslator) | \(e_t=\Psi(t)\); queries \(q_t\) |
| **L5** Hierarchy coherence | parent ≥ child | True-path biology + CAFA propagation | MCM / C-HMCNN; prop=max at eval |
| **L6** Species | taxon | Organism-specific process/localization priors | taxon embedding |

**Not** Phase-I headline granularity (GUARDRAILS / measure-first): whole-protein contact maps, MD trajectories, raw attention = “signal peptide,” learned MoE over experts.

---

## 3. Pipeline as composition (current live path)

\[
\begin{aligned}
p_{\mathrm{knn}} &= \mathrm{knn\_sharp}_{T=5,k=50,\gamma=0}^{\mathrm{aspect}}(s;\mathcal{D}_{\mathrm{train}\cup\mathrm{val}})\\
z_{\mathrm{HPSA}} &= \mathrm{HPSA}_\theta\big(H_{\mathrm{ESM35M}}, e_t, d_{\mathrm{IPR}}, \mathrm{taxon}, p_{\mathrm{knn}}\big)\\
\hat p &= \mathcal{C}_{\mathrm{blend}}\big(p_{\mathrm{knn}},\; \sigma(z_{\mathrm{HPSA}}),\; \mathrm{bin}(\mathrm{id})\big)
\end{aligned}
\]

with mandatory reporters: mean-pool linear probe, TRIV-3 frequency prior.

---

## 4. Critical scrutiny of live / in-house components

Legend: **KEEP** · **FIX** · **UPGRADE** · **REPLACE** · **KILL**

| # | Component | Scientific backing | Failure / weakness | Verdict | Better substitute (if any) |
|---|---|---|---|---|---|
| 1 | **DIAMOND + knn_sharp** \(w=\mathrm{bits}\,e^{(\mathrm{pident}-\max)/T}\) | Homology bar (Rost); HiGO-R2 alone ≈0.72 IA-Fw; DeepGOPlus DiamondScore lineage | −0.023 vs PFA likely IA/OBO/vocab, not algorithm death | **KEEP + FIX** parity | None as prior; SPROF-GO *diffusion* is optional refine only |
| 2 | **Hard identity-bin blend** | Ontologue-PK Δ=+0.073; AltereGO: score-level fusion > embed fusion; GUARDRAILS: MoE hurts | Discontinuous; ignores mid-ID continuum; bins coarse | **UPGRADE** (keep as ablation) | **InterLabelGO+** \(w=\alpha+(1-\alpha)e^{-k\overline{\mathrm{ID}}}\) — continuous, published, same score-level philosophy |
| 3 | **HPSA softplus λ(id)·logit(p_knn)** | Intent: in-network retrieval (HiGO-R3 design) | Under-specified vs InterLabelGO+; double-counts with hard blend; λ learned on skewed ID | **REPLACE** as primary fusion | InterLabelGO+ post-hoc weight; drop or freeze in-network λ when post-hoc \(\mathcal{C}\) is on |
| 4 | **Frozen ESM2-35M only** | Cheap; GUARDRAILS capacity ladder | Schmirler 2024: finetune/PEFT almost always helps; frozen loses D | **REPLACE default** | **Schmirler LoRA(q,v,r=8)** on metric path; 150M ladder later |
| 5 | **Random `term_emb` → TF-IDF `label_text`** | Text init > noise (ProtNote/TransFew spirit) | TF-IDF ≠ semantic sentence emb; misses graph-aware GO (STAR-GO) | **UPGRADE** | **STAR-GO-style**: def encoder + hierarchical integrate (we already have anc-mean \(A\); swap encoder to E5/BioBERT; bake-off) |
| 6 | **Ancestor-mean queries** \(q_t=e_t+\mathrm{mean\,anc}\) | GO DAG inductive bias without GAT | Weaker than full STAR-GO hierarchical *processing order* | **KEEP** (light STAR-GO) | Full STAR-GO stack only if bake-off wins |
| 7 | **MCM (C-HMCNN)** | Hierarchy coherence; CAFA prop=max sibling | Applied as soft MCM on probs — OK | **KEEP** | DeepGO-SE entailment = different paradigm; not drop-in |
| 8 | **InterPro multi-hot channel** | Domains carry function (FunFams, DPFunc); +0.013 historical | Leak-sensitive; InterPro2GO alone failed | **KEEP** as feature w/ ablation | Not InterPro2GO baseline |
| 9 | **Taxon embedding** | Species-specific annotation priors | Weak alone | **KEEP** | — |
| 10 | **Mean-pool / TRIV-3** | Discipline baselines (GUARDRAILS) | Not predictors of record | **KEEP** forever | — |
| 11 | **cafaeval IA-Fmax** | CAFA / Clark–Radivojac | Must match PFA IA/OBO | **KEEP + FIX** | — |
| 12 | **Wave-5 STLE / ForwardHead / inverted pos_weight** | — | Unscored / broken | **KILL** on metric path | Prot2Text-V2 *components* only after IA-capable GO recovery |
| 13 | **Learned stacker / MoE** | — | GUARDRAILS: val↑ test↓ | **KILL** | Score-level \(\mathcal{C}\) only |
| 14 | **Contacts / MD / ProstT5 as headline** | Structure–function intuition | Empirically no signal / below shuffle | **KILL** Phase I | Magneton/ectended measure-first only |

### 4.1 Scrutiny summary (honest)

- The **homology prior** is the strongest justified piece; neural path is secondary until fusion + PEFT + label semantics are fixed.
- The weakest *in-house* inventions relative to literature are: **(i)** softplus λ fusion, **(ii)** frozen-only ESM default, **(iii)** TF-IDF as stand-in for ProtNote/STAR-GO label encoders, **(iv)** discontinuous hard bins as the *only* \(\mathcal{C}\).
- Best-supported substitutes **now**: InterLabelGO+ dynamic score fusion; Schmirler LoRA; STAR-GO/ProtNote semantic label encoder bake-off.

---

## 5. Target composition after scrutiny

\[
\begin{aligned}
H &\leftarrow \mathrm{ESM2}^{\mathrm{LoRA}}(s) && \text{(Schmirler)}\\
e_t &\leftarrow \Psi_{\mathrm{text}}(\mathrm{name},\mathrm{def})\;\text{then}\; q_t=e_t+A e && \text{(ProtNote/STAR-GO lite)}\\
z &\leftarrow \mathrm{HPSA}_{\theta\setminus\lambda}(H,q,d) && \text{no in-network λ primary}\\
\hat p &= w(\overline{\mathrm{ID}})\,p_{\mathrm{knn}} + \big(1-w(\overline{\mathrm{ID}})\big)\,\sigma(z)\\
w(\overline{\mathrm{ID}}) &= \alpha + (1-\alpha)\,e^{-k\,\overline{\mathrm{ID}}/100} && \text{(InterLabelGO+)}
\end{aligned}
\]

Hard-bin blend retained as **ablation B**. MCM + IA-Fmax unchanged.  
GO-GPT hierarchy / Prot2Text instruction = later fit-gated layers, not blockers.

---

## 6. Implementation order (from this framing)

1. **Math + scrutiny doc** (this file). — **done**  
2. **REPLACE** primary fusion with InterLabelGO+ \(w(\overline{\mathrm{ID}})\) in `blend.py` / eval. — **done** (`fusion: interlabelgo_dynamic`; hard-bin kept as ablation; `knn_fusion: false`)  
3. **REPLACE** frozen default with Schmirler LoRA on metric path. — **blocked until live ESM+LoRA train path** (current metric path trains HPSA on *cached frozen* residue states; flipping `peft:` alone does not backprop into ESM). Next eng: live LoRA encode during train or post-LoRA re-embed.  
4. Disable in-network λ when InterLabelGO+ on. — **done** (`knn_fusion: false`)  
5. STAR-GO vs E5 vs TF-IDF bake-off for \(\Psi\). — pending  
6. Parallel: knn IA/OBO **FIX**. — pending  

Kill tests: vs knn alone; vs hard-bin blend; vs frozen HPSA; mean-pool/TRIV always printed; no SOTA claim until `claim_gate`.
