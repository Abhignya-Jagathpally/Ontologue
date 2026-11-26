# 06 — SOTA Numeric Targets and InterPro Revalidation Plan

Scope note: as with every file in `research_workspace/literature/`, every
recommendation here is checked against `GUARDRAILS.md`. This note's specific
job is to ground "beating SOTA" in actual numbers from papers named in
`bib.txt`, to say plainly where a number could not be verified, and to turn
the GUARDRAILS correction on InterPro into a pre-registered ablation design
rather than a re-assertion of the old (leak-exposed) positive number.

## 1. Concrete numeric SOTA targets from `bib.txt`

Numbers below come from web search against each paper's own text, a
third-party comparison table that cites the paper, or (where marked) a
reviewer-response document rather than the final typeset table. Every entry
names its benchmark explicitly, because **CAFA-style Fmax is not one
number** — it depends on which time-delayed test window, which "no-knowledge"
filter, and which max-train/test-identity cap were used, and these differ
paper to paper even when all of them say "CAFA."

| Paper | Sub-ontology | Fmax / AUPR | Benchmark | Core method (one sentence) |
|---|---|---|---|---|
| **DeepGOPlus** (Kulmanov & Hoehndorf 2020 — direct predecessor of DeepGO-SE, same lab) | MFO / BPO / CCO | Fmax 0.557 / 0.390 / 0.614 | CAFA3 official evaluation, reproduced with training restricted to CAFA3-era data | CNN sequence motif classifier blended with DiamondScore (BLAST-style homology transfer). |
| **DeepGO-SE** (Kulmanov, Guzman-Vega, Duek Roggli, Lane, Arold, Hoehndorf, *Nat. Mach. Intell.* 6:220, 2024) | MFO | Fmax **~0.554** per a secondary source (news summary of the paper, ~7% over DeepGOZero/MLP baselines) | Not independently confirmed which exact test window; likely the paper's own time-delayed CAFA-style split | Models GO as a description logic and learns an approximate-semantic-entailment embedding (protein + ontology axioms jointly), rather than a flat multi-label classifier. |
| **DeepGO-SE** (same paper) | MFO / BPO / CCO | Fmax 0.491 / 0.413 / 0.641, per a *different* third-party comparison table | A test set capped at ≤95% max train/test sequence identity (not CAFA3 directly) | Same method as above. |
| **SPROF-GO** (Yuan et al., *Briefings in Bioinformatics* 24(3), 2023) | MFO / BPO / CCO (order as stated by the authors) | **Numeric Fmax/AUPR not found in available sources** — the paper's abstract reports only relative AUPR gains of +14.5% / +27.3% / +10.1% over the strongest prior sequence/network baselines on its three sub-ontology test sets | Authors' own held-out test split (not independently characterized here) | Pretrained PLM embeddings + self-attention residue pooling, refined by homology-based label diffusion over sequence-similarity neighbors. |
| **InterLabelGO+** (Liu, Zhang, Freddolino, *Bioinformatics* 40(11):btae655, 2024) | MF/BP/CC | **Numeric Fmax not found in available sources.** The only competitive-performance signal located: a preliminary version of the method ranked 6th of 1625 teams in the CAFA5 challenge (rank only, not a comparable Fmax) | CAFA5 | ESM2 last-three-layer features through small neural nets, dynamically weighted against DIAMOND homology search. |
| **DPFunc** (Wang et al., *Nat. Commun.* 16:70, 2025) | MF / CC / BP | Fmax ≈ 0.635 / 0.655 / 0.453 (DPFunc, retrained), vs. NetGO3.0 ≈ 0.631 / 0.636 / 0.488 | Per a reviewer-response document associated with the paper, **not the final published table** — treat as provisional until checked against the printed Table | Routes a domain-scan signal (InterPro/Pfam-style) through a domain-guided attention block that also attends over a structure graph; ablating the domain-attention block drops median AUPR 12–16% depending on sub-ontology. |
| **NetGO3.0** (Wang et al., *Genomics, Proteomics & Bioinformatics* 21:349, 2023) | MF / CC / BP | Fmax ≈ 0.631 / 0.636 / 0.488 (cross-referenced from the same DPFunc reviewer-response table, not NetGO3.0's own paper directly) | Same caveat as above | Seven-component ensemble (sequence similarity, domain, network propagation, text-mining, and an ESM-1b-based LR-ESM learner replacing NetGO2.0's Seq-RNN component). |
| **PhiGnet, GOBeacon, ProtNote, TransFew, TALE+** | — | **Numeric Fmax/AUPR not found in available sources** despite targeted search; cite as direction-only references | — | PhiGnet: structure-*skeptical*, builds residue activation scores from evolutionary couplings/MSA rather than predicted 3D structure. ProtNote: multimodal free-text label encoder supporting zero-shot GO prediction, reportedly matching ProteInfer in the supervised setting and beating baselines zero-shot (no absolute number located). TransFew: ESM2-t48 representations fused with learned GO-label embeddings via cross-attention, aimed at rare-term robustness. GOBeacon and TALE+: method descriptions available in `bib.txt`'s citation list, but no Fmax table was located. |

Two numbers in this table disagree for the *same model* (DeepGO-SE MFO:
0.554 vs. 0.491) because they come from two different downstream benchmarks.
That is not a contradiction to resolve — it is the comparability caveat this
section is required to flag, stated as data rather than assertion.

## 2. What "beating SOTA" can and cannot mean for this project

Two independent sources of non-comparability apply here, and conflating
either with a real SOTA comparison would be a false claim:

**(a) This project's own split is dominated by near-duplicate train/test
pairs.** `RESULTS.md` §3b measured this directly on the real
`wanglab/gogpt-training-data` / `bioreason-pro-test-data` pairing: 97.1% of
test proteins sit at ≥80% sequence identity to a training protein, and the
30–80% intermediate-identity band is *empty* on both val and test. Any
Fmax computed on this exact split — this project's own mean_pool (0.1339)
and triv3 (0.1598) test numbers included — is substantially an easy-homolog
measurement, not a generalization measurement, exactly as GUARDRAILS.md
already documented for GO-GPT/BioReason-Pro's own published numbers ("~96%
train/test overlap... homology memorization, not generalization").

**(b) The SOTA papers in Section 1 were measured on CAFA's own time-delayed
benchmark** — proteins that gained experimental annotation *after* a
submission deadline, which is a structurally harder, lower-leakage design
than a static train/test split carved out of one HuggingFace dataset
snapshot. GUARDRAILS.md already records that when SPROF-GO, DeepGOPlus,
DeepGO-SE, and InterLabelGO+ were re-measured on this project's prior
repos' *own* repaired forecast benchmark, they scored *worse* than this
project's frozen mean-pool baseline — i.e., "try a stronger published model"
was already tried and did not transfer. That outcome is itself evidence that
cross-paper number-copying is the wrong move, independent of today's result.

Given both (a) and (b), a defensible report **cannot** say "this project's
Fmax of X beats DeepGO-SE's Y" — the two X and Y were never measured on the
same proteins, the same negative-label depth, or the same identity-leakage
profile. What a defensible report **can** do:

1. Report this project's own numbers on its own split, compared only against
   baselines run through the *same* pipeline, same split, same seeds: frozen
   mean-pool, TRIV-3 (already in `RESULTS.md` §3b), DIAMOND homology transfer
   (used for splitting but not yet run as a scored baseline in this
   project — add it), and GO-GPT/BioReason-Pro's own published numbers
   *re-measured* on this project's repaired/identity-capped split rather than
   quoted from their paper.
2. Separately, and explicitly labeled as non-comparable, note where this
   project's own-split number sits relative to the Section 1 literature
   figures — as context, never as a claim of superiority or inferiority.
3. If a tighter, lower-leakage split is built later (e.g., excluding `ge80`
   test rows, or re-clustering at a stricter MMseqs2 threshold the way
   GUARDRAILS.md's "what actually worked" section describes), that becomes
   the only split on which a cross-paper comparison is even worth attempting
   — and even then, caveated by evaluation-protocol differences (IA weighting
   source, negative-label depth, GO release version).

## 3. InterPro revalidation plan

GUARDRAILS.md records two InterPro findings that point opposite directions:
"InterPro domain evidence as grounding (+0.013, mostly BP)" is listed under
"what actually worked," but the just-added correction states that number was
leak-exposed and reverses on a repaired/temporal split, and that
InterPro2GO as a standalone baseline lost even to the frequency baseline
(0.066 vs 0.288) on Ontologue-PK's leak-repaired split. The resolution is not
to pick a side — it is to re-run the comparison on *this* project's own
leak-repaired split before InterPro is trusted as a positive feature in the
headline model.

**Design.** Train two otherwise-identical configurations of this project's
`SparseTermLocalHead`/blend architecture once it exists:
- **Arm A (no-InterPro):** current feature set only (ESM2 pooled embeddings
  ± species/taxon embedding ± hierarchy-constrained decoding), no domain
  evidence channel.
- **Arm B (with-InterPro):** identical architecture, plus an InterPro
  domain-evidence feature appended at the same point in the pipeline.

Both arms: same leak-repaired, identity-bin-stratified split (the one that
produced the `ge80`/`no_hit` table in `RESULTS.md` §3b, or a tighter
successor split that empties the `ge80` bin); same 5 seeds; same optimizer,
epochs, and vocabulary. Score both on Fmax, Smin, AUPR, AUC, MCC, separately
per MF/BP/CC sub-ontology (9 metric×ontology cells, plus any pooled/micro
variant reported) — each cell is one hypothesis test, so apply
Holm-Bonferroni correction across the full cell set before accepting any
single win. Compute a bootstrap 95% CI (resampling proteins, not residues,
≥1,000 resamples) on the Fmax delta between Arm B and Arm A per sub-ontology.

**Decision rule.** Fold InterPro into the headline model only if, on this
project's own repaired test split: the Holm-corrected p-value for the
Fmax delta is significant, **and** the bootstrap 95% CI for that delta
excludes zero, **and** the win replicates across sub-ontologies in the same
direction it is claimed for (GUARDRAILS.md's original +0.013 was "mostly
BP" — a BP-only win should be reported as a BP-only win, not generalized to
MF/CC). If any of those three conditions fails, report InterPro as a
negative/non-significant ablation and leave it out of the headline model —
exactly the outcome already found for InterPro2GO as a standalone baseline,
and consistent with treating a once-positive, now-reversed number as
evidence of a leak, not evidence of a real effect.

## 4. Feasibility and priority of the untested ideas

**Gated/zero-init GAT residual** — worth a small, scoped attempt in Phase I:
the prior GAT failure (-0.018) was explicitly confounded by a "query
overwrite bug," not a clean negative result, and a zero-initialized gate
(identity at init, so it cannot overwrite query information by construction)
directly targets that confound rather than repeating it. **InterPro-as-
learned-embedding without the leaky interpro2go table** — worth attempting,
arguably first: it is the most direct, literature-grounded answer to the
exact flaw (a leaky lookup table) that burned both prior repos, and it feeds
straight into the Section 3 ablation as the "with-InterPro" arm's feature
design. **Label-query self-attention over top-256 candidates** — backlog: it
sits close in spirit to this project's 0-for-4 record on learned
routing/gating (dense local-evidence router, two-expert MoE gate, stacker/
reranker, 8-slot pooling), and restricting the attention to label-space
rather than residue-space does not obviously escape that pattern; attempt
only behind a tight pre-registration, after the InterPro ablation is
resolved. **TabR-style label-embedding retrieval** — backlog: this project
already has a working, guardrail-compliant retrieval design (the
`ReverseRetriever` nearest-neighbor GO→sequence path, and the non-learned
per-identity-bin DIAMOND blend that beat DIAMOND alone, Δ=+0.073); a second
retrieval mechanism needs a reason to exist distinct from what already
works, which hasn't been made yet. **Scaling STLE from ESM2-8M to 650M
within the identity-bin blend** — backlog, do not prioritize: GUARDRAILS.md
already records that "STLE residual-ensemble near-miss wins evaporate under
tighter stats/bigger validation/bigger backbone" at Ontologue-PK — this is
close enough to a repeat of that exact experiment that it should not be
re-run on scale alone; if attempted at all, it needs a mechanism change
beyond backbone size to count as a new test, not a confirmation of the old
one.
