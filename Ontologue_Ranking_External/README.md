# Ontologue — locked candidate ranker evaluation

This add-on **does not train or tune** any model. It loads the user's own trusted candidate-ranking checkpoint, frozen thresholds and original Evidence Routing training references. It evaluates all six existing methods, including homology and max ensemble, on the existing BioReason-Pro dataset (historical/descriptive) or an independently specified benchmark. It does not establish a SOTA claim. It checks the parent's locked source/data/configuration, ranker parent identity and vocabulary; the earlier ranker manifest did not include model/threshold hashes, so this evaluator snapshots those hashes before reading benchmark labels. Only load a checkpoint you created and trust: joblib is executable pickle.

## Run on the original GPU workstation

Use the same Python environment (including compatible LightGBM), DIAMOND, MMseqs2 and cafaeval used in the existing runs. The original source tree and locked parent run must be unchanged. Existing development and query residue caches are reused if available; supply explicit cache paths if not discovered. For a missing query cache add `--build-query-cache` (only frozen inference; ensure storage quota is adequate). DIAMOND is recomputed against the original training references to avoid stale query mappings. The previously required MMseqs2 host compatibility workaround must still be available. The output directory must not exist.

```bash
python main.py \
  --repo /absolute/path/to/ontologue_evidence_routing \
  --run /absolute/path/to/ontologue_evidence_routing/runs/ontologue-01 \
  --ranked /absolute/path/to/ontologue_candidate_ranking/runs/candidate-ranking-01 \
  --out /absolute/path/to/runs/ranking-external-01 \
  --device cuda --trust-checkpoint
```

An optional `--benchmark /absolute/path/to/benchmark.yaml` accepts the same input schema as the parent data loader, e.g. `path: fresh_temporal.jsonl` (relative to the YAML) with one JSON record per line containing protein_id, sequence, go_ids; or `repo`, `split`, `revision` (pinned 40-character HF commit). The user must independently verify the release, evidence and temporal cutoff; supplying another file alone does not ensure an independent benchmark. `--query-cache` can point to a cache with all query sequences, and `--cache` to the development cache. No extra feature sources or models are introduced. Full real external execution is untested here. Metrics densify one aspect at a time and need substantial RAM; outputs include full and strict nonoverlap prediction TSVs, so verify storage quota first. No automatic resume; if official evaluator fails, intermediate metrics and predictions remain and can be evaluated with cafaeval separately.

## Outputs

`input_manifest.json`, `overlap.json`, `label_coverage.json`, `metrics.json`, `paired_fixed_f.json`, `thresholds.json`, `predictions/`, `official/`, `nonoverlap/`, `complete.json`. Internal metrics exclude out-of-vocabulary truth; the official evaluation writes the ontology-mapped full truth. Strict nonoverlap excludes any accession or exact sequence found anywhere in development. Neither exact nonoverlap nor MMseqs grouping alone guarantees remote-family independence. Intervals are exploratory and not multiplicity-adjusted. Previously used BioReason-Pro is not an untouched test. Candidate ranking models observed annotations rather than biological negatives. Calibration is not a proof of biological probability.

## Verification

The synthetic audit was replayed using a separately fitted fixture checkpoint from the unchanged prior Candidate Ranking source, with no fit or threshold selection in this evaluator. All metrics for all six methods and all three GO aspects matched the prior fixture run exactly. The fixture is not evidence of external generalization. The official CAFA and real-data paths have not been executed here.
