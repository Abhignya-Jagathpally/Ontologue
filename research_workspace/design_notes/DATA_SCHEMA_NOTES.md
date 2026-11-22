# Real schema findings: wanglab/gogpt-training-data & bioreason-pro-test-data

Checked directly against both HF datasets on 2026-11-22 (network access to
the Hub works from this machine). Recorded here because goal.md explicitly
asks for the data to be checked for cleanliness/harmonization before use,
and this is a real harmonization issue, not a hypothetical one.

- GO annotations are in a column named **`go_ids`**, not `go_terms` (the
  first draft of `pipeline/data_preprocessing.py`/`data_balance.py` assumed
  `go_terms` and silently dropped every single row as "malformed" until
  this was caught and fixed).
- **Schema mismatch between the two datasets**: in `gogpt-training-data`
  (train), `go_ids` is a real `List(Value('string'))` column. In
  `bioreason-pro-test-data` (test), the same field is stored as
  `Value('string')` -- i.e. the Python repr of a list, e.g.
  `"['GO:0003674', 'GO:0008200', ...]"`, not an actual list. Fixed in
  `pipeline/data_preprocessing._normalize_go_ids`, which `ast.literal_eval`s
  a string value before anything downstream touches it.
- Both datasets also carry, per row: `go_bp` / `go_mf` / `go_cc` (the three
  GO sub-ontologies split out), `interpro_ids` + `interpro_location`,
  `subcellular_location`, `structure_path`, `string_id` /
  `interaction_partners` / `ppi_formatted`, `organism`, `protein_function`.
  These are exactly the kind of extra grounding signal GUARDRAILS.md says
  helped before (InterPro domain evidence, +0.013) -- worth wiring into
  `pipeline/feature_extraction.py`/`auxiliary_heads.py` in a later wave
  rather than re-downloading it from elsewhere.
- `go_cc`, `structure_path`, `string_id`, `interaction_partners` are often
  `None` per-row (sparse) -- any code consuming them must handle that, not
  assume presence.

## mmseqs2 is now installed

Static binary at
`/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/mmseqs/bin/mmseqs`
(no apt/root access on this machine, downloaded directly from
mmseqs.com/latest). `source scripts/env.sh` puts it on `PATH` so
`pipeline/data_preprocessing.py` takes the real homology-aware
identity-stratified split path (verified end-to-end on 2026-11-22) instead
of the honestly-labeled random fallback. DIAMOND is not yet installed;
mmseqs2 alone is sufficient for the proven method.
