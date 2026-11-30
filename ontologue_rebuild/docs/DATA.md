# Data contract

Base: wanglab/gogpt-training-data (HF train split; public card approximately 120k records). External: wanglab/bioreason-pro-test-data (8,630 records in PFA report). Pin both HF revisions and the encoder to 40-character commit SHAs. The training dataset has list-valued GO IDs while the external data has string-valued GO IDs; the parser extracts explicit GO identifiers from either. Do not silently collapse isoforms or conflicting accessions. Check raw labels against dated GOA evidence and qualifier records before publication; the HF GO IDs alone do not establish experimentally verified truth or distinguish NOT annotations. Exact accession and exact sequence overlap are reported separately, not automatically interpreted as leakage: temporal partial-knowledge tasks can legitimately contain them. The official benchmark protocol still needs its historical annotation-delta reconstruction verified.

## Enrichment from ectended_Data_Table.txt

All five requested fields are supported by the local evidence join. These are prepared sidecar inputs, not live database downloads. Do not join by protein name alone. The proposed sources and intended use:

| Field | Sources | Intended independent evaluation |
|---|---|---|
| residue_contact_map | AlphaFold DB / PDB | Sparse structure, residue-contact auxiliary supervision; prior raw feature experiment failed |
| residue_distance_matrix | AlphaFold DB / PDB | Geometry with mapped coordinates and chain identity; no default fusion |
| residue_conservation_scores | ConSurf / dated MMseqs homolog MSA | Conservation-only ablation, never use future homolog annotations |
| active_site_positions | M-CSA | Positive site localization, not a complete negative mask |
| ligand_binding_residues | BioLiP2 | Ligand-specific positive site localization, not a complete negative mask |

For each entry in `evidence` in the YAML supply `{field: active_site_positions, path: /absolute/dated/sites.jsonl}`. JSONL row format:

```json
{"protein_id":"ACCESSION","sequence_sha256":"SHA256_OF_UPPERCASE_SEQUENCE","release_date":"2023-02-01","source":"M-CSA","release":"PINNED_RELEASE_ID","value":[12,31]}
```

Matrix value format: `{"path":"matrix.npz","shape":[L,L],"sha256":"..."}` with verified coordinate mapping. The join validates the declared shape and file hash; actual matrix semantics, missing-residue masks, chain mapping, distance units, contact thresholds and provenance must be validated upstream. Null means missing. Site indices are 1-based; conservation arrays must have length L. Release date must be ISO 8601 YYYY-MM-DD. This is a schema and integration path, not a claim that source datasets were downloaded or mapped. It intentionally does not use current descriptions, protein names, annotated subcellular localization, existing GO predictions, PPI text or InterPro GO mappings as model input. These may leak the target or post-cutoff evidence.

External benchmark protocol: use pinned historical OBO and IA files. For exact PFA comparability use GO 2023-01-01, CAFA5 IA, identical reference accession sets, official cafaeval normalization and the same ground truth; our cluster-held-out training reference is deliberately different. An additional fresh temporal benchmark and a family/species-disjoint benchmark must be registered before model selection. External evaluation is disabled for fixture mode. Do not use test scores to select model variants.
