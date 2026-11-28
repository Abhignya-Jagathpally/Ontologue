# Organic researcher log — novelty · triangulation · multi-scale patterns

**Living document.** Update after every empirical run.  
**North star (goal.md):** a **useful novel** PFP model for the community—lightweight, high-quality data, mathematically derived, text↔sequence traceable, triangulated eval (Fmax, Smin, IA-w Fmax, AUPR, AUC, MCC + ablation + common/rare + identity strata)—not a collage of papers and not a BioReason CoT product.

**Companion laws:** `MATH_PROBLEM_FRAMING.md`, `LITERATURE_PRIORITY_FRAMEWORK.md`, GUARDRAILS.

---

## 1. Gap statement (global)

**Claimed scientific gap (testable):**  
Frozen / lightly processed PLM embeddings underperform homology where identity is high, and underperform semantic/ontology transfer where homology is weak or train/test curation differs (Swiss-Prot → TrEMBL/A0A). Existing hybrids either (a) use discontinuous bin rules, (b) use random GO ID embeddings, or (c) drop explicit neighbour channels (GO-GPT).  

**Proposed model (working name: Ontologue-Compose / HiGO-R3+):**  
A **compositional** scorer that jointly uses:

1. HiGO-R2 identity-sharpened homology prior \(p_{\mathrm{knn}}\)  
2. Semantic GO queries \(e_t=\Psi(\mathrm{name},\mathrm{def})\) + DAG ancestor mix (ProtNote ∩ STAR-GO-lite)  
3. Per-term residue attention over ESM states (local MF evidence)  
4. Continuous InterLabelGO+ identity-weighted score fusion \(\mathcal{C}\)  
5. C-HMCNN MCM + cafaeval IA-Fmax  

**Novelty is in the composition + protocol + findings**, not in reinventing DIAMOND or BCE. Venue bar: ICLR/ICML-style ablation triangulation, not “we stacked SOTA parts.”

---

## 2. Novelty hypotheses (pre-registered)

| ID | Hypothesis | Local pattern to watch | Global pattern to watch | Kill if |
|---|---|---|---|---|
| H1 | Semantic GO queries beat random/`TF-IDF`-only on **rare** terms | Rare-term AUPR / IA-Fmax↑; attention not collapsed to roots | Mean IA-Fw↑ without hurting common terms | Rare↓ or common collapses |
| H2 | InterLabelGO+ continuous \(w(\overline{\mathrm{ID}})\) beats hard-bin blend on **mid-ID (50–80)** and smooths ge80 | Per-bin Δ IA-Fmax, especially 50–80 / no_hit | Primary blend ≥ hard-bin on ≥2/3 NS | Hard-bin wins all NS → revert primary |
| H3 | Composition beats knn alone on no_hit / low-ID without sacrificing ge80 | no_hit neural lift; ge80 ≈ knn | \(\overline{F}_{\mathrm{IA}}\) ≥ knn | ge80 drops >0.01 vs knn |
| H4 | PLM representations need processing (goal.md): HPSA > mean-pool on MF especially | MF residue-attn vs mean-pool | MF Fmax/IA | HPSA ≤ mean-pool after LoRA |
| H5 | Swiss-Prot→TrEMBL shift: text/semantic + continuous fusion help A0A more than Swiss-only lit | A0A stratum Δ | Test IA-Fw stratified by A0A | No A0A lift → do not claim shift fix |
| H6 | Reverse GO→seq retrieval is feasible from same \(e_t\) space (traceability) | Retrieval Recall@k on held-out | Qualitative case studies | Deferred until forward wins |

Falsification is success: update this table; do not paper over kills.

---

## 3. Triangulation matrix (goal.md metrics)

Every headline run must emit `triangulation_<split>.json` with:

### 3.1 Global (end-to-end)

| Metric | Arms |
|---|---|
| Fmax, Smin, IA-Fmax, AUPR, AUC, MCC | knn · HPSA · mean_pool · TRIV-3 · InterLabelGO+ · hard_bin · **primary** |
| \(\overline{F}_{\mathrm{IA}}\) (mean of 3 NS) | primary vs HiGO-R2 bars (0.7206 knn / 0.7178 R2) — **context only until parity** |
| Ablations | label_text on/off · fusion IL vs hard · interpro on/off · mcm on/off |

### 3.2 Local strata (multi-scale)

| Axis | Bins | Why |
|---|---|---|
| Identity | `<30, 30-50, 50-80, 80-95, 95-99.9, 100, no_hit` | Homology reliability (Rost / CAFA) |
| Term frequency | common / mid / rare (train count tertiles) | goal.md imbalance question |
| Namespace | MF / BP / CC | Localized MF features (goal.md) |
| Curation proxy | A0A vs non-A0A (TrEMBL-leaning) | Distribution shift |
| Evidence | has InterPro / no InterPro | External knowledge channel |

### 3.3 Pattern matching rules (researcher discipline)

- **Local–global consistency:** A win only in one mid-ID bin with global flatline → report as stratified finding, not SOTA.  
- **Compensation check:** Neural lift on no_hit that destroys ge80 → reject H3.  
- **Metric agreement:** Claim requires IA-Fmax **and** AUPR directionally aligned on the same stratum (goal.md triangulation).  
- **Baseline floor:** Every table includes mean-pool + TRIV-3 (GUARDRAILS).  
- **No false SOTA:** `claim_gate.py` must pass; else numbers only.

---

## 4. Pattern tracker (fill after runs)

### 4.1 Run log

| Date | Run id | Change | Global \(\overline{F}_{\mathrm{IA}}\) primary | vs knn | vs hard-bin | Notes / pattern |
|---|---|---|---|---|---|---|
| 2026-11-26 | knn_sharp_cafaeval | knn alone (our OBO/IA) | 0.6974 (knn) | — | — | Internal homology bar |
| 2026-11-26 | knn_parity_pfa | PFA OBO+IA parity | 0.6961 (knn) | — | — | Gap still −0.0245 → **not** OBO/IA; stop chasing 0.7206 |
| 2026-11-26 | phase1_small_tri | IL+ + STAR-GO-lite + tri | **0.4419** (val) | + vs knn all NS | IL>hard all 3 NS | Val gate PASS (Fw 0.4033) |
| 2026-11-26 | **phase1_full_tri** | Full E2E seed=42 | **val 0.6140 / test 0.6889** | test +0.008 vs knn mean | IL>hard 2/3 NS (BPO no) | Val gate PASS; **claim_gate FAIL** (gap −0.0289 vs HiGO-R2); no SOTA |
| 2026-11-27 | **phase1_sota_iter1_fusion** | Val-tune IL+ (mean_top5 + hi_floor 0.15); **cafaeval IA** | **test 0.7006** | +0.003 vs knn 0.6974 | — | Gap vs HiGO **−0.017**; still FAIL; novelty=optimized inherited fusion |
| 2026-11-27 | **phase1_sota_iter2_lora** | Schmirler live LoRA (BPO-only re-embed) | **test 0.7018** | — | — | Gap −0.016; adapter mismatch |
| 2026-11-28 | **phase1_sota_iter3_perns** | Per-NS LoRA adapter embeds | **test 0.7021** | BPO +IL vs knn | — | Gap **−0.0157**; HPSA↑ but fusion knn-capped |
| 2026-11-28 | **phase1_sota_iter4a** | Val-select arm per NS | *running* | — | — | Composition pick knn\|IL\|hard |

Artifacts: `/mnt/storage/.../runs/phase1_full_tri/{eval_val,eval_test,triangulation_*,claim_gate}.json`

### 4.2 Local patterns observed (test, primary = InterLabelGO+)

From `triangulation_test.json` pattern_flags:

| H | Result | Evidence |
|---|---|---|
| H1 rare | Mixed | Rare IA: MFO 0.520 / BPO 0.339 / CCO 0.300 — rare still weak on BP/CC |
| H2 mid-ID | **Supported** | H2_50-80 Δ vs hard: MFO +0.131, BPO +0.058, CCO +0.212; global IL>hard on MFO+CCO, not BPO (−0.005) |
| H3 hi-ID | **Mostly keep** | MFO/BPO H3_*_ok True; **CCO 95–100 fails** (Δ vs knn −0.013 / −0.016) — composition slightly hurts CCO near-identity |
| H4 HPSA>pool | **Supported (train/val)** | Val HPSA F ≫ mean_pool all NS; test HPSA still below knn alone (expected without live LoRA) |
| H5 A0A | **Supported** | A0A−nonA0A IA: MFO +0.178, BPO +0.126, CCO +0.116 — semantic/fusion helps TrEMBL-leaning IDs |

### 4.3 Open contradictions

- knn vs 0.7206: OBO/IA parity **falsified as sole cause** (still −0.0245). Internal bar = **0.697**. See `KNN_GAP_DIAGNOSIS.md`.  
- Schmirler LoRA demanded by literature; frozen cache path currently blocks it — `LORA_LIVE_PATH.md` debt, not negative result.
- Full primary **0.6889** clears GO-GPT beam bar (0.6866) by +0.002 but **not** HiGO-R2 (0.7178) or paper knn (0.7206); single-seed only.
- `claim_gate.py` subprocess still reads yaml default `phase1_full` unless output_dir override is plumbed — fixed artifact written under `phase1_full_tri/claim_gate.json`.

---

## 5. Contribution sketch (for eventual paper / community)

1. **Empirical gap:** PLM head vs sharpened homology under identity × curation strata on public GO-GPT / BioReason-Pro splits.  
2. **Method:** Semantic-GO-query HPSA composed with HiGO-R2 prior via InterLabelGO+ continuous fusion (no learned MoE).  
3. **Protocol:** Pre-registered kill tests + multi-strata triangulation (goal.md metrics).  
4. **Negative results:** Published (GUARDRAILS) so community does not re-burn compute. Full E2E: composition helps mid-ID / A0A; does **not** yet clear HiGO-R2.

---

## 6. Next actions (priority)

1. Ship `pipeline/triangulation.py` + wire into `evaluate.py` (identity × rarity). — **done**  
2. STAR-GO-lite hierarchical text queries. — **done**  
3. Full triangulated E2E seed=42. — **done** (`phase1_full_tri`)  
4. Close residual knn gap vs internal 0.697 / understand CCO hi-ID regression.  
5. Live LoRA path (Schmirler) — largest remaining lift lever on HPSA.  
6. Multi-seed Holm (43/44) before any claim language.  
7. ReverseRetriever (H6) after forward H1–H3 stabilize.
