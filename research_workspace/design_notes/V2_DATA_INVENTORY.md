# Stage 1 data inventory (goal.md line 17)

Audited 2026-11-25 against HuggingFace `wanglab/*` and local caches under
`/mnt/storage/.../ontologue_phase1/hf_cache`. This is the source of truth for
what “all the training data from BioReason-Pro + gogpt-training-data” means.

## Required sources (goal.md)

| Role | Dataset | Splits / N | Notes |
|---|---|---|---|
| Train (named) | `wanglab/gogpt-training-data` | train 120,143 + validation 13,349 → **133,492** unique `protein_id` | Core GO-GPT columns (seq, go_ids, InterPro, sparse `structure_path`) |
| Train (BioReason-Pro, richest) | `wanglab/bioreason-pro-v2` | train **133,114** + test 8,084 | Superset schema: UniProt `features`, `pdb_ids`, denser `structure_path` (~86% of a 5k sample), reasoning text, taxid, releases |
| Train (BioReason-Pro SFT) | `wanglab/bioreason-pro-sft-reasoning-data` | train 117,002 + val 7,365 | Strict **subset** of gogpt ids (earlier measure: 124,367 ⊆ 133,492). Adds reasoning / leaf GO text for instruction cases |
| Train (BioReason-Pro RL) | `wanglab/bioreason-pro-rl-reasoning-data` | train **9,197** | RL preference / reasoning rows — for alignment case, not the classifier label matrix |
| Test (named) | `wanglab/bioreason-pro-test-data` | test **8,630** | Official temporal test; `go_ids` stored as stringified lists |

## Auxiliary BioReason-Pro assets (integrate “as needed”)

| Dataset | Purpose vs `ectended_Data_Table.txt` |
|---|---|
| `wanglab/bioreason-pro-structures` | AlphaFold/PDB structures behind `structure_path` → **structural contacts** channel |
| `wanglab/bioreason-pro-go-embeddings` | Precomputed GO text embeddings → optional paper-RAFT / term-query init |
| `wanglab/protein_catalogue` | Catalogue metadata (inspect before use) |

Local sibling copy (move into Ontologue store, do not train from PFA paths):
`PFA/cafa6/external/BioReason-Pro-github/data/structures/` (+ download scripts).

## ID overlap (measured)

- v2 train ∩ gogpt ids: **132,590**; v2-only **524**; gogpt-only **902**.
- Official test ∩ v2 train: **512** → must drop these from train (goal.md cleanliness + no exact knowledge).
- Official test ∩ v2 test split: **7,460** / 8,630 — v2’s own test is **not** a drop-in replacement for `bioreason-pro-test-data`; goal.md’s named test wins.

## `ectended_Data_Table.txt` → concrete columns

| Priority | Planned column | Concrete source in *this* stack | Guardrail note |
|---|---|---|---|
| 1 Contacts | `residue_contact_map` / distances | Derive from AF CIF/PDB via `structure_path` + `bioreason-pro-structures` (and/or moved PFA structure tree) | GUARDRAILS: bolted contact features failed once — ship as **aux loss / ablation**, not assumed Fmax lift |
| 2 Conservation | `residue_conservation_scores` | MMseqs2 MSA over train homologues (bin already installed); weak seed: UniProt feature type `conserved_site` | Primary honest conservation path = MSA |
| 3 Binding / catalytic sites | `active_site_positions`, `ligand_binding_residues` | UniProt `features` already on v2: types `ACT_SITE`, `BINDING`, `SITE`, `METAL`, `NP_BIND`, … (~55% of a 5k sample have ≥1 such feature) | Aux supervision only; never as eval input for sequence-only claims |

## Harmonised train construction (what the loader must do)

1. Load **v2 train** as the preferred row when ids collide (richer features).
2. Append **gogpt-only** proteins (902) from `gogpt-training-data` (train+validation), filling missing extended columns with empty/None.
3. Attach SFT/RL reasoning fields by `protein_id` join where present (instruction / alignment cases).
4. Drop any train row whose `protein_id` **or** exact `sequence` appears in `bioreason-pro-test-data`.
5. Dedup remaining train by exact sequence (union GO labels).
6. Seeded val holdout from train (or reproduce PFA TV as a *secondary* reference split only after this HF path exists).
7. Print coverage for InterPro, structure_path, ACT_SITE/BINDING, pdb_ids, reasoning text at every step.

## What we will **not** do

- Train silently off PFA `proc_gogpt_tv2` as a substitute for this HF integration.
- Concatenate SFT onto gogpt without dedup (duplicates only).
- Treat v2’s 8,084-row test as the goal.md test set.
