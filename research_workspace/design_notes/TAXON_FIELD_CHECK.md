# Taxon/organism field check: raw HuggingFace schemas vs. repo claim

## Why this check happened

`pipeline/model.py` (around line 472-487) builds `TaxonEmbedding` but leaves
it unwired (`n_taxa=1` placeholder), with this comment:

> "TaxonEmbedding: no dataset row loaded by this pipeline (wanglab/gogpt-
> training-data, wanglab/bioreason-pro-test-data, wanglab/bioreason-pro-
> sft-reasoning-data) carries a taxon/organism/species field -- grepped
> pipeline/data_loading.py and pipeline/data_preprocessing.py for
> taxon|organism|species this session, no hits."

That grep was run against this repo's own loader code, not against the raw
HF dataset schemas. This check goes to the source: it loads each of the
three configured HF datasets directly (via `datasets.load_dataset`, using
the project's already-populated `cache_dir` from `configs/phase1.yaml` ->
`data.cache_dir`, i.e. `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/hf_cache`,
so no new large download was triggered -- all three were already cached
under `hf_cache/hub/datasets--wanglab--*`) and inspects `.features` /
`.column_names` plus samples of the data itself.

## What `pipeline/data_loading.py` currently loads (read in full)

`load_datasets()` in `pipeline/data_loading.py` loads:
- `train_source` = `wanglab/gogpt-training-data` (primary train)
- `test_source` = `wanglab/bioreason-pro-test-data`
- `extra_train_sources` = `[wanglab/bioreason-pro-sft-reasoning-data]`

Critically, **nothing in this file drops columns**. `_project_to_minimal_schema`
only *adds* a unified `go_ids` column (via `.map`) when a dataset doesn't
already have one; it returns the dataset unchanged otherwise (`dataset.map`
preserves all existing columns, it does not project them away).
`_harmonize_columns` only *adds* missing columns (as all-None, cast to the
right type) so two datasets can be concatenated -- it never removes a
column either. So any column present in the raw HF dataset (`organism`
included) survives `load_datasets()` untouched and is still present in the
`datasets.Dataset` objects returned in `{"train": ..., "test": ...}`.

Downstream, `pipeline/data_preprocessing.py` line 58-59 does
`train_rows = list(raw["train"])` / `test_rows = list(raw["test"])`, which
iterates the HF `Dataset` and returns one full dict per row (every column,
`organism` included) -- `_dedupe_sequences` and `_drop_malformed` only
filter rows in/out and reassign `go_ids`, they never narrow a row dict down
to a fixed key set. So the `organism` column is already flowing, unmodified,
all the way into `train_rows`/`test_rows` row dicts today. The repo's
"grepped ... no hits" comment is checking the wrong thing: the literal
string `organism` was never referenced in loader *code* (because nothing in
that code names columns explicitly except `sequence`/`go_ids`/`id`), but the
column itself has been present and flowing through the whole time.

## Raw schema findings (ground truth, read directly from each HF dataset)

Script used (read-only, not committed, run from the project's `venv` against
the project's configured `cache_dir`):
`/tmp/.../scratchpad/check_taxon_fields.py` and a follow-up
`check_organism_full.py` (full-dataset null-rate pass). Both just call
`datasets.load_dataset(name, cache_dir=<configs/phase1.yaml data.cache_dir>)`
and inspect `.features`/`.column_names`/row values -- no pipeline file was
touched.

### wanglab/gogpt-training-data (120,143 rows, primary train source)
Columns: `protein_id, protein_names, protein_function, organism, length,
subcellular_location, sequence, go_ids, go_bp, go_mf, go_cc, structure_path,
string_id, interaction_partners, interpro_ids, interpro_location,
ppi_formatted`
- `organism`: `Value('string')`, **120,143/120,143 (100.00%) non-null**,
  2,962 unique values.
- Sample values: `"Rattus norvegicus (Rat)"`, `"Mus musculus (Mouse)"`,
  `"Salmonella typhimurium (strain LT2 / SGSC1412 / ATCC 700720)"`,
  `"Danio rerio (Zebrafish) (Brachydanio rerio)"`.
- Top counts: Homo sapiens (Human) 21,809; Arabidopsis thaliana 12,997; Mus
  musculus 12,869; Drosophila melanogaster 10,753; Rattus norvegicus 7,843.

### wanglab/bioreason-pro-test-data (8,630 rows, test source)
Columns: `protein_id, protein_names, protein_function, organism,
subcellular_location, go_ids, go_bp, go_mf, go_cc, sequence, length,
interpro_ids, interpro_location, structure_path, interpro_formatted,
go_pred, ppi_formatted`
- `organism`: `Value('string')`, **8,630/8,630 (100.00%) non-null**, 215
  unique values.
- Top counts: Danio rerio 3,899; Rattus norvegicus 1,675; Homo sapiens
  1,648; Mus musculus 274; Drosophila melanogaster 230.

### wanglab/bioreason-pro-sft-reasoning-data (117,002 rows, extra train source)
Columns: `protein_id, protein_names, protein_function, organism, length,
subcellular_location, sequence, go_ids, go_bp, go_mf, go_cc, structure_path,
string_id, interaction_partners, interpro_ids, interpro_location,
ppi_formatted, interpro_formatted, go_bp_leaf, go_mf_leaf, go_cc_leaf,
reasoning, final_answer, go_pred, go_pred_leaf`
- `organism`: `Value('string')`, **117,002/117,002 (100.00%) non-null**,
  2,825 unique values.
- Top counts: Homo sapiens 21,701; Mus musculus 12,744; Arabidopsis
  thaliana 12,515; Drosophila melanogaster 10,373; Rattus norvegicus 8,045.

No `taxon_id`/`taxonomy_id`/`tax_id`/`ncbi_taxon`/`lineage` column exists on
any of the three sources -- the only taxon-like field is `organism`, a
free-text UniProt-style string of the form `"<Genus species> (<common
name>) [(<strain/synonym>)]"`, not a raw numeric NCBI taxon ID. It is
present and 100% populated on every row of all three raw datasets.

## What would need to change to wire it up

1. **No change needed in `pipeline/data_loading.py`** -- `organism` already
   passes through `load_datasets()` untouched (confirmed above; this file's
   row/column handling never drops it). This differs from the task's
   assumption that `data_loading.py`'s row-dict construction would need the
   one-line change -- it doesn't, because that file never narrows columns in
   the first place.
2. **No change needed in `pipeline/data_preprocessing.py`** for the same
   reason -- `list(raw["train"])` / `list(raw["test"])` already carries
   `organism` into every row dict (`_dedupe_sequences`/`_drop_malformed`
   don't filter it out).
3. The actual gap is in **`pipeline/feature_extraction.py`**: `_extract_split`
   (and its caller `extract_features`) explicitly threads only
   `embeddings`/`go_ids`/`protein_ids`/`sequences` through per batch (see
   `sequences = [row["sequence"] for row in batch_rows]` ... `sequences_all.extend(sequences)`
   ... returned as `"sequences": sequences_all`). A mirrored addition --
   `organisms = [row.get("organism") for row in batch_rows]` /
   `organisms_all.extend(organisms)` / add `"organisms": organisms_all` to
   the returned dict -- is the one place that currently drops the field
   before it reaches the model stage.
4. **`pipeline/model.py`**'s `TaxonEmbedding` consumes integer taxon ids,
   not free-text organism strings, so wiring it up for real also needs a
   small organism-string -> integer-id vocabulary (built once from the
   training split's unique `organism` values, analogous to how
   `_resolve_vocab_size`/GO-term vocab building already works elsewhere in
   this file) before `taxon_embedding.forward(taxon_ids)` can be called with
   real ids instead of the current `n_taxa=1` placeholder.

## Verdict

A genuine, well-populated organism field exists on all three raw sources
under the exact column name `organism` (100% non-null in every one, sampled
at full dataset size, not just a small peek). It is UniProt-style free text
(species + common name + optional strain), not a numeric taxon ID, so
`TaxonEmbedding` wiring needs a small string->id vocabulary step in
`pipeline/model.py` plus threading the field through
`pipeline/feature_extraction.py` (not `data_loading.py`, which already
passes it through unchanged) -- but the data to make this work is real and
present, contradicting the repo comment's claim that no such field exists.

taxon_field: FOUND (organism)
