# Data contract (PhD packaging)

Exact sources for the Ontologue-v2 metric spine (`loader_contract=gogpt_primary_v1`).

## Metric-path corpora

| Role | HuggingFace / path | Notes |
|---|---|---|
| Train labels + sequences | `wanglab/gogpt-training-data` | Primary train |
| Test | `wanglab/bioreason-pro-test-data` | Temporal / held-out test |
| Extra train (Ontologue master Wave5) | `wanglab/bioreason-pro-sft-reasoning-data` | Concatenated in Ontologue `phase1.yaml`; **out of v2 metric path** unless re-enabled |
| Feature-join only | `wanglab/bioreason-pro-v2` | `ectended_Data_Table.txt` columns (structure_path, sites, InterPro, …) |
| Alignment corpora (optional) | `wanglab/bioreason-pro-rl-reasoning-data` | Not in IA-Fw claim path |
| Structures | `wanglab/bioreason-pro-structures` | Kill-tests / aux; not primary IA-Fw |
| GO text embeddings | `wanglab/bioreason-pro-go-embeddings` | Inventory only |
| Catalogue | `wanglab/protein_catalogue` | Inventory only |

## Ontology / IA (required for HiGO-comparable claims)

| Artifact | Path / rule |
|---|---|
| Live scientific OBO | configured `go.obo_path` (current go-basic) |
| Live IA | train-estimated Clark–Radivojac on train vocab |
| PFA parity-only OBO+IA | `configs/cases/knn_parity_pfa_obo.yaml` → PFA `go-basic_gogpt.obo` + `IA.txt` |

**Do not mix** shipped PFA `IA.txt` into the scientific claim path without documenting it as a parity case (`KNN_PARITY_BOUND.md`).

## Split / leak policy

- Homology-aware train/val carve + cluster leak repair (MMseqs2)
- knn DB = train∪val with **val self-exclusion** at score time
- Report identity-bin and term-rarity tables alongside global IA-Fw

## Packaging rule

A public README may list these datasets. A **“better than SOTA”** sentence is forbidden until `claim_gate.json` has `sota_claim_allowed=true` (multi-seed+Holm+ablations).
