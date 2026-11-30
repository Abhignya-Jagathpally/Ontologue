# Data contract and chronology

## Base data

- GO-GPT training data: https://huggingface.co/datasets/wanglab/gogpt-training-data (dataset viewer: approximately 120k training rows; `protein_id`, `sequence`, `go_ids` list).
- BioReason-Pro test: https://huggingface.co/datasets/wanglab/bioreason-pro-test-data (8,630 records; `go_ids` is a string containing GO identifiers).
- The BioReason-Pro v2 manuscript (https://www.biorxiv.org/content/10.64898/2026.03.19.712954v2.full) reports a temporal protocol: pre-November 2022 annotation training and new experimental annotations in March 2023–February 2024 for test proteins lacking earlier target-aspect annotations. This description does **not** prove that every record/field in the independently published GO-GPT dataset matches that cutoff. Verify release metadata and benchmark eligibility, including evidence codes, before asserting a temporal claim. The input datasets have not been downloaded in this environment.

The loader uses only `protein_id`, `sequence`, `go_ids`. It deliberately ignores `protein_function`, `go_pred`, `protein_names`, InterPro/PPI text and other label-derived information. It canonicalizes GO alternate IDs; obsolete/unmapped terms are excluded and external unmapped truth counts are reported. Input identifiers must be unique. Exact sequence duplicates cannot span cohorts. The label lists are parsed using GO identifier syntax, not arbitrary executable text. The base dataset does not supply per-annotation dates/evidence codes in these three input columns; the cutoff configuration is a declared provenance contract, not an automatic filter. Construct a historical evidence-qualified dataset upstream if needed.

## Ontology and IA

Use archived GO OBO and matching information-accretion weights from the intended benchmark, with verified release date and hashes. The internal ontology is a same-aspect DAG using `is_a` and `part_of` only; roots are removed. `regulates` is not a generic subclass relation. Real mode refuses absent IA or vocabulary terms missing IA. Check official evaluator relation semantics and version before comparing published results.

## Splits and coverage

Train, early, route, calibrate, audit are separate sequence clusters. Default 90% identity clustering with bilateral 80% coverage is for mixed evolutionary distances, not a family-disjoint guarantee; MMseqs search and clustering are heuristic. Separate 30% track investigates remote generalization. DIAMOND hits quantify actual nearest discovered similarity and coverage; a no-hit observation depends on database and search parameters, not absence of biological homology. Compare against a matched reference database, and record all tool versions.

For external validation, report all benchmark proteins and a subset without any development accession or exact sequence match. This does not exclude all remote evolutionary relationships. Independently clustered external groups are used for bootstrap fixed-threshold contrasts. A fresh temporal test requires external labels that were not used for prior development or earlier project decisions.

## Additional evidence (optional audit only)

Supported fields: `residue_contact_map`, `residue_distance_matrix`, `residue_conservation_scores`, `active_site_positions`, `ligand_binding_residues`. Join JSONL files through `evidence` config entries `{field, path}`. Each record contains `protein_id`, exact `sequence_sha256`, `source`, `release`, `release_date` (ISO YYYY-MM-DD), `value`. Sites are one-based, conservation arrays match sequence length; structures use `{path, sha256, shape}` pointing to a precomputed matrix. Source releases must not exceed the declared cutoff. These fields are not downloaded by the pipeline or consumed as model features. The join currently validates declared matrix shape and file hash, not actual matrix content or biological correctness. Construct these fields from versioned AlphaFold/PDB, M-CSA, BioLiP, and conservation calculations; avoid post-cutoff data and label leakage. Missing evidence is null, not a negative label.

## Comparator files

For each matched external model (native GO-GPT, BioReason-Pro, SPROF-GO, EIHR-PROT, and any CAFA model with compatible training/reference data), supply a three-column TSV `protein_id<TAB>GO:nnnnnnn<TAB>score`. No header. Score must be [0,1]. The configuration `comparators` is a list of `{name, path, sha256, development_thresholds}` entries, with optional thresholds keyed by full aspect names. Without development thresholds a descriptive 0.5 cutoff is used for the internal fixed metric; it is not a validated operating point. Record method version, source training data, search reference, inference parameters and source predictions. The native files are retained for official CAFA evaluation; internal projections cannot substitute for full GO evaluation. The adapter does not generate these predictions or establish matching provenance by itself. Never copy published aggregate scores into matched predictions.
