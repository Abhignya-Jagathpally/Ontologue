# HiGO-R3 — Phase I design locked to goal.md

Date: 2026-11-25. Implements `goal.md` PHASE I only. Builds on PFA's HiGO-R2
(already the SOTA row on this exact test: weighted-Fmax 0.718) and Ontologue-PK /
GUARDRAILS lessons. Does **not** re-run failures in GUARDRAILS.md.

## 1. Gap PLMs leave open (goal.md § novelty)

Frozen / lightly-adapted PLM embeddings alone lose to homology transfer wherever
identity ≥ 95% (53% of this test). Generative PLMs (GO-GPT) win mid-bins by
memorising close homologues into weights, without an explicit neighbour
channel. The gap: **a single model that copies near-duplicates, attends over
residues for mid/remote homologues, respects the GO DAG, and is selected on a
temporal validation set that matches the test's identity × organism cells.**

HiGO-R2 already closes most of that gap. HiGO-R3 finishes R2's unfinished
ladder and adds the external-knowledge channel goal.md asks for (InterPro
domain spans) without a learned fusion gate.

## 2. Mapping to arXiv:2408.13296v1 (7 stages)

Official stage names from the paper (Ch. 2–9), confirmed 2026-11-25:

| # | Stage (exact name) | HiGO-R3 / Ontologue Phase I realisation |
|---|---|---|
| 1 | Dataset Preparation | **Mandatory path (goal.md line 17):** load `wanglab/gogpt-training-data` + **all** BioReason-Pro training sources, test = `wanglab/bioreason-pro-test-data` only; move any copies that live in PFA/Ontologue-PK into this repo’s store; clean/harmonise (`protein_id`, `go_ids` list-vs-string); dedup + accession + MMseqs2 leak repair; imbalance via the **training objective** (not metric switching). Integrate `ectended_Data_Table.txt` channels in recommended order (contacts → conservation → binding/catalytic sites) with ablations — the file is a feature plan, not a row table. Do **not** treat PFA `proc_gogpt_tv2` as a substitute for this load path (it may be reused only as a verified reference split after the HF path reproduces it). |
| 2 | Model Initialisation | Domain PLM: frozen ESM2-3B (blocks 1–30) + scalar-mix {18,22,26,30}; ProtT5-XL as second ensemble member (goal.md ProtTrans check). Multi-label head, not a chat LLM. |
| 3 | Training Environment Setup | H100, bf16, length-bucketed token budget, SDPA, AdamW / Schedule-Free kill test; BCE/ASL/IA-weighted multi-label loss; printed stage logs. |
| 4 | Fine-Tuning (partial or full) | Task-specific SFT of the head; PEFT cases (LoRA/Adapter/Prefix/Prompt) wired; winning path keeps 3B frozen (R2: LoRA-3B cost ≫ gain). Instruction-formatted seq→GO is an ablation case, not the headline. |
| 5 | Evaluation and Validation | Per-namespace Fmax, IA-Fmax, Smin, AUPR, AUC, MCC, Jaccard; identity-bin + **common/mid/rare term** strata; bootstrap + Holm; compare against PFA `compare_paper` preds under matching protocol. |
| 6 | Deployment | `scripts/run_v2.sh` / `run_higo_r3.sh`; PTQ utility retained; QAT/pruning declined (no latency target). |
| 7 | Monitoring and Maintenance | `runs_log.jsonl`, stage banners; retrain trigger when GO/annotation distribution drifts. |

### Naming trap: “RAFT” in the paper ≠ Ontologue’s RAFT

In arXiv:2408.13296v1, **RAFT = Retrieval-Augmented Fine-Tuning** (retrieve GO/literature context while fine-tuning). Ontologue’s `pipeline/alignment.py` “RAFT” is **reward-ranked SFT** (filter generations by a reward, then re-SFT) — a different method. For goal.md alignment with the guide:

- Paper-RAFT → retrieval over GO text / InterPro / neighbour annotations during FT (fits HiGO’s kNN + InterPro channels).
- Ontologue reward-RAFT / DPO / RLHF → documented cases only; DPO/RLHF need preference pairs we do not have for GO; Wave-5 ForwardHead collapsed (V2_DIAGNOSIS.md), so generative alignment is not the metric path.

## 3. Novel model (HiGO-R3 forward pass)

Inputs per protein: sequence → ESM2-3B residue states H ∈ R^{L×D} (windowed
if L>1022), taxon id, InterPro domain multi-hot + span-pooled vectors,
DIAMOND kNN prior p_knn ∈ [0,1]^T.

1. **Scalar mix** of layers {18,22,26,30} → H̃ ∈ R^{L×D}; project to d=256.
2. **Per-term query** q_t = e_t + mean_{a ∈ anc(t)} e_a (hier_query).
3. **Residue attention (SDPA softmax for train/score; entmax only for explain.py)**
   α_t = softmax(q_t K^⊤ / √d) over residues; v_t = α_t V.
4. **InterPro channel (new vs R2):** ctx ← ctx + tanh(α_ipr) · LN(I · W_ipr),
   where I is the protein's InterPro multi-hot. Domain-span means of H̃ are
   an optional second view for MF (localised features, goal.md).
5. **Logit:** z^H_t = gelu(v_t)·q_t + b_t (+ taxon).
6. **Retrieval fusion (in-network, identity-conditioned):**
   z_t = z^H_t + λ_t(id) · logit(clip p_knn) + g_t·φ_t.
7. **C-HMCNN MCM** so parent ≥ child; MCLoss with IA weights.
8. **Stacker** (cross-fit on TV, test-like cell weights) + per-(aspect×bin)
   temperature + final propagate_max. **Not** a learned MoE gate
   (GUARDRAILS failure).

Novelty vs HiGO-R2: InterPro span/domain channel; SDPA pooling (R2 kept
entmax everywhere); ProtT5 ensemble member; residue cache now feasible on
`/mnt/storage`; Schedule-Free optimiser kill-tested. Novelty vs bib.txt
SOTA: per-term identity-conditioned retrieval *inside* the network +
temporal-TV selection protocol (DeepGOPlus uses one global DIAMOND mix;
SPROF-GO diffuses over a homology graph; GO-GPT has no neighbour channel).

## 4. Guardrails compliance

| Avoided (GUARDRAILS) | Why R3 is different |
|---|---|
| Dense residue router | Hard/SDPA attention with **per-term** queries + MCM, already measured to win as HiGO |
| Learned MoE / stacker on random val | Cross-fit stacker on **temporal TV** with test-like weights |
| GO-graph GAT on queries | hier_query = ancestor mean, not a GAT |
| Contact / MD / ProstT5 channels | Declined; InterPro is the external-knowledge path that already helped (+0.013) |
| STLE O(B·T·L) materialisation | SDPA keeps memory O(B(T+L)d); optional candidate restriction from kNN∪top-H |

## 5. Small-sample go / no-go

**Prerequisite:** Stage 1 data bundle built from the HF sources in goal.md
(not a silent PFA-parquet shortcut), with printed coverage for
`ectended_Data_Table` channels actually present (even if a channel is
ablated off for the first small run).

Then run `v2_small`: ~4k train / ~800 val rows from that bundle, 2 epochs,
frozen ESM2-35M HiGO-R3 head. Proceed to full only if prints show:

1. train loss decreasing across epochs;
2. val Fw_mean ≥ 0.35 after epoch 2 (35M LoRA reached 0.45 after epoch 1 on TV2);
3. MCM active (no parent < child violations in a sample);
4. homology prior non-zero on ≥ 80% of val rows with a hit.

## 6. Full-run success bar

On `compare_paper` S3_all protocol (same N, same harness as the leaderboard):

- Beat HiGO-R2 weighted-Fmax **0.7178** with bootstrap lower CI > 0 over R2
  (paired, protein-level), OR beat it on ≥ 2 of 3 namespaces with Holm-adjusted
  significance.
- Beat GO-GPT beam (0.6864) and BioReason-Pro RL (0.6490) on the same table.
- Report all metrics per namespace; never max-across-namespaces Fmax.
- One test look only; all selection on TV.
