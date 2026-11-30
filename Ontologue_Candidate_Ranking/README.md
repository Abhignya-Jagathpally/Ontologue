# Ontologue — candidate ranking experiment

The real functional retrieval audit showed that raw mean-pooled ESM2 cosine neighbours improved observed GO candidate recall, while the supervised projection degraded retrieval. This experiment discards that projection, not the original frozen embeddings. It is an exploratory follow-on, not a new SOTA method or a reproduction of GOAlpha. It trains a LightGBM LambdaRank model (binary observed annotation relevance, not confirmed biological negatives) independently for each GO aspect, using only the prior routing cohort and training-only references. The new candidate set includes every nonzero homology term and up to 100 additional highest-scoring embedding terms per aspect; hierarchy closure may add further ancestors. A frequency-top-K control, raw homology, raw cosine retrieval, score max, and missing-aspect fallback are evaluated independently. No new biological data or encoder training is required.

## Usage

Use the **original Evidence Routing** repository and intact full development run that produced the earlier locked results, not the Functional Retrieval add-on or its output. Install dependencies into the same environment. The parent data and source hashes must still match; parent `route.hits.tsv`, `calibrate.hits.tsv`, `audit.hits.tsv` and full residue cache must be available. `--cache` can specify its location. The new output directory must not exist. Relative parent data paths are interpreted relative to the parent repo.

```bash
pip install 'lightgbm>=4.0'
python -m unittest discover -s tests -v
bash scripts/run.sh --repo /absolute/path/to/original/Ontologue \
  --run /absolute/path/to/runs/ontologue-01 \
  --out /absolute/path/to/runs/candidate-ranking-01 \
  --config configs/pilot.yaml --device cuda
```

The ranker trains on CPU, batched exact KNN uses the requested device. All references and GO features are fixed from the training set. Real mode will not recreate the residue cache. It reads the original residue cache multiple times; use a fast storage path. It keeps sparse score matrices, but computes metrics one aspect at a time using dense arrays and the original parent metric functions; a machine with ample RAM (e.g. 32–64 GB) is recommended. No external test is opened. A failed run is not resumed automatically; choose a new output path or archive incomplete output. The source repository is not modified. For an entirely offline cached data load, consider `HF_HUB_OFFLINE=1`.

## Evidence and limits

- `route` fits rankers; the existing `calibrate` cohort is split by cluster into two disjoint parts for monotone candidate calibration and threshold selection; `audit` is exploratory because it has already informed design. These are not fresh confirmatory data.
- Inputs are GO term frequency, information accretion (IA), ontology depth, length, aspect-specific alignment statistics, and independent homology and embedding scores. IA is a feature and evaluation weight, not a LambdaRank loss weight. No structural or per-reference transferability model is implemented. Feature importance is descriptive, not causal. No verified negative annotations are available in this experiment.
- Candidate calibration uses observed labels within the selected candidate distribution, before GO max closure. Scores after closure are not claimed to be calibrated biological probabilities. A candidate is not guaranteed to remain above threshold simply because it came from homology. The untouched homology scores are a separate baseline.
- Full support varies between methods. The ranker retains all nonzero homology candidates and caps added embedding candidates; the score-max baseline is unrestricted. Compare actual predictive metrics rather than claiming matched candidate counts. Neither CAFA official results nor SOTA comparisons are produced here. Parent internal metrics restrict truth to the train-supported vocabulary; final research must include out-of-vocabulary truth and matched official CAFA evaluation.
- `metrics.json` reports internal weighted/unweighted Fmax, macro AUPR, Smin, MCC, micro-label accuracy, exact set accuracy and calibrated-cohort frozen threshold F-score for all six methods. `paired_fixed_f.json` gives paired cluster-bootstrap differences ranker minus each baseline (all, no-hit, remote hits, remote/no-hit, well-covered close hits); exploratory unadjusted intervals. `feature_importance.json`, `thresholds.json`, `manifest.json`, `ranker.joblib` record the run. Never unpickle an untrusted joblib file.

## Smoke verification

The supplied logs and metrics were generated with the archived Evidence Routing synthetic fixture, not real protein data. The ranker tied raw embedding BP, lost to the best simple CC baseline, and marginally improved MF. This does not establish biological superiority. Four unit tests passed. To reproduce, point `--repo` at the unmodified extracted Evidence Routing repository, `--run` at its `verification` directory, use `configs/smoke.yaml`, `--device cpu`, and a new `--out` directory.

## Research gate

Require improvement against the strongest simple baseline at frozen thresholds, examine precision-recall and Smin alongside Fmax, and verify no-hit gains beyond frequency. If the ranker fails, do not tune repeatedly on the audit. Test new evidence (larger frozen PLMs or structure/domain/profile retrieval) on separately designated development cohorts. Only then consider a per-reference GO transferability model with curated positives/negative evidence and new temporal evaluation. This experiment is a ranking baseline for that question, not the proposed novel contribution.
