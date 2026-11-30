# Ontologue: functional retrieval experiment

This add-on tests whether a training-supervised embedding projection adds observed GO candidate coverage beyond the locked Ontologue homology baseline. It is **not a complete new protein function predictor, native GO Metric reproduction, PU-GO implementation, or SOTA result**. It neither opens the external test nor alters the existing run. It requires the earlier Ontologue Evidence Routing source tree and an intact completed run. No model downloads or new DIAMOND searches are needed if the pinned dataset and cache are already available locally.

## Research basis

- Fine-tuning protein embeddings for functional similarity evaluation (2024), DOI: 10.1093/bioinformatics/btae445, https://github.com/mofradlab/go_metric. The paper fine-tunes language models, then uses inverse-distance Euclidean KNN (K=5). This experiment uses a much cheaper supervised projection of frozen mean residue embeddings; it is a test of the principle, not a reproduction. Both Euclidean K=5 and cosine K=50 are included.
- SPROF-GO (2023), DOI: 10.1093/bib/bbad117, https://github.com/biomed-AI/SPROF-GO.
- PU-GO (2024), https://academic.oup.com/bioinformatics/article/40/Supplement_1/i401/7700893, https://github.com/bio-ontology-research-group/PU-GO. The projection uses downweighted unknown annotations, not PU-GO's actual ranking objective.
- CLEAN (2023), https://github.com/tttianhao/CLEAN. Relevant to EC annotation, not implemented here.
- EPERep (2026), https://github.com/luo-group/EPERep. Evolutionary profile augmentation is a follow-on experiment, not implemented here.
- ProtNote (2025), https://github.com/microsoft/protnote. Semantic discovery is a follow-on experiment, not implemented here.

## Run against your existing full experiment

Use your existing Ontologue Python environment (including `datasets` for Hugging Face data). Set absolute paths to the actual original source, run directory, and new output directory. The source must match the lock, not a modified checkout. If relative data paths appear in the locked configuration, run from the original repository as handled by `main.py`. `--cache` is optional; the original shared cache path is reconstructed automatically from the configuration and sequence hashes. The new output directory must not exist.

```bash
bash scripts/run.sh \
  --repo /absolute/path/to/original/Ontologue \
  --run /absolute/path/to/runs/ontologue-01 \
  --out /absolute/path/to/runs/functional-retrieval-01 \
  --config configs/pilot.yaml --device cuda
```

`pilot.yaml` means a small **model**, not a subsampled dataset. It uses all existing training, early and audit records. CPU also works (`--device cpu`). Exact batched KNN uses bounded GPU memory, but runtime depends on the dataset and hardware; it is not an approximate FAISS index. Read-only mean pooling scans the existing residue file without duplicating it. The real pipeline requires the old `audit.hits.tsv`; the original query keys must match. A dataset load may contact Hugging Face if not cached; set `HF_HUB_OFFLINE=1` if appropriate.

### Smoke test

Unzip the previous Ontologue_Evidence_Routing.zip into another directory; its bundled `verification` run contains the original lock and fixture. Run from this add-on root:

```bash
python -m unittest discover -s tests -v
bash scripts/run.sh --repo /absolute/path/to/Ontologue \
  --run /absolute/path/to/Ontologue/verification \
  --out /absolute/path/to/functional-smoke-01 \
  --config configs/smoke.yaml --device cpu
```

The smoke path can regenerate the small fixture-only residue cache. Real mode refuses a missing cache. Verification logs and JSON included here were actually generated using the previous archived source and fixture, not real proteins.

## Outputs

- `candidate_metrics.json`: observed macro protein recall/precision, IA-weighted micro recall, missing-homology positive recall, candidate counts, stratified by GO aspect and identity. All methods ranked with the same cap per aspect, dropping zero scores; actual counts reported. Labels are ancestor-propagated and restricted to the training vocabulary. Unknown labels count as unobserved for descriptive precision, not confirmed negatives.
- `paired_recall.json`: cluster-bootstrap differences in mean observed recall relative to existing homology transfer, all proteins and remote/no-hit group; exploratory intervals, not multiplicity-adjusted.
- `history.json`, `projection.pt`: small supervised projection trained on train, checkpoint chosen by early loss only.
- `manifest.json`: parent lock digest, config and cohort sizes. Existing audit cohort is now exploratory; do not report as fresh confirmation.

## Interpretation

Compare raw and projected retrieval at the same candidate budgets (20 and 100). Compare the fixed score-max diagnostic to homology and raw embeddings, checking actual candidate counts and observed precision alongside recall. A gain at fixed budget is more meaningful than expanding the union indefinitely. Score max is not calibrated and does not constitute a final ranking method. If projection is worse than raw, do not integrate it; if both fail, try stronger PLMs or profile/structure search. If complementarity is real, evaluate out-of-fold query/reference/GO transferability with evidence-aware supervision and then matched official CAFA benchmarking. This add-on does not calculate Fmax/Smin or establish SOTA.

Do not run this repeatedly on the BioReason external benchmark. No external data is accessed by the experiment.
