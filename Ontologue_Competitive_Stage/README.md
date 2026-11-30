# Competitive stage for Ontologue Unified

This is an additive execution stage for the **existing repaired Unified** repository. It does not replace the data pipeline, goal.md, historic checkpoints, split, or site dataset. It does not assert novelty or SOTA. Site supervision failed its single-seed development gate (GO-only 0.39458; aligned 0.36839; shuffled 0.36990); do not scale this objective unchanged. Full-reference sharp vote was 0.43989 on the same 512 validation proteins. All 7 available locked files in the latest compact archive matched their recorded hashes. Only 238,035 of 4,362,269 supplied annotation pairs were corroborated by the historical crosscheck; all original labels remain available, not verified negatives or experimentally proven positives. No structure/conservation evidence was materialized.

## Actual methods

* Official PU-GO `nn.py` imported from the pinned repository at `7e6bce9c27ccf48e5f6860af4a815525032f7d82`. `PUModel` and `pu_ranking_loss_multi` are executed directly; the first linear layer changes input width from the original 5120-dimensional ESM2-15B to the selected encoder's width. The same native DGPRO head serves the matched observed-label BCE arm. This is a controlled port, **not** reproduction of the paper's full ESM2-15B configuration. Prior 1e-4 and 12 fixed epochs are initial choices; AdamW, batch size 128 and the per-aspect mask differ from the original protocol. The PU loss uses native prevalence-scaled priors. There is no trainable PLM in this stage. Native source: https://github.com/bio-ontology-research-group/PU-GO ; publication https://academic.oup.com/bioinformatics/article/40/Supplement_1/i401/7700893.
* Frozen ESM2-650M (default), ESM2-35M and optional ProtT5-XL, immutable HF revisions. Non-overlapping windows of 1022 residues, residue-weighted mean, no truncation; window boundary effects remain. Full training and validation partition features cached with IDs and hashes; no gradient graph storage. Every protein appears in its observed aspect's training data; all train-observed terms retained. Missing aspect excluded from training. Supplied labels used as observed positives; not all independently verified. Dense logits/labels only within minibatches, sparse evaluation and chunked scoring.
* Existing Unified `SharpTransfer` (PFA sharpened formula), full development reference, `--more-sensitive`, best HSP, top 50 unique subjects, per-aspect normalization. This is not the entire native HiGO-R2 stacker or exact historical DB size convention. Frequency per annotated aspect, and fixed no-aspect-support fallback (no learned fusion). Scores outside a neural method's vocabulary remain accessible via retrieval; fallback leaves supported namespaces unchanged **before** common top-1500 export cap. Native full HiGO-R2 historical checkpoint is not a fair comparator on its own training-derived split.
* Original PFA `Ontology`, `Scorer`, `to_submission` from pinned `402e7632f6627ae4a96eac759f3fde8484071f80`, plus official cafaeval CLI. All candidate methods use same query cohort, ontology, truth, IA and top-1500, .01 cutoff and 3-decimal rounding. Validation selects highest mean IA-Fmax, locks per-aspect thresholds. Audit is forbidden if point gain vs sharp vote < .005 or if a baseline wins. Confirmation exports selected candidate + sharp vote, frequency (and constituent neural method if fallback wins), fixed F, paired cluster bootstrap, full common-vocabulary observed AP, AUROC, MCC, Jaccard, exact-set and pair accuracy. AP/AUC are on the exported, hierarchy-propagated, quantized scores (missing scores zero); macro AP across terms present in truth, macro AUC only terms with both observed states. Official Fmax/Smin in `official/`. Audit is not a new temporal benchmark and does not establish SOTA.
* Native GOAlpha demo script calls official upstream code and weights, not an imitation. It is separate from the training-derived benchmark because its training provenance for those records is not established.

## Install (existing Unified root)

Extract this zip somewhere separate. Copy the new files, refusing overwrite if they already exist. Use the repaired Unified environment that ran the site stage; PyTorch, numpy, pandas, scipy, PyYAML, scikit-learn, transformers, sentencepiece (ProtT5 only), DIAMOND and cafaeval are required. Review existing disk quota and GPU availability before downloading. Native source setup uses shallow pinned Git fetches. If the pinned PFA source is already recovered, reuse it by editing `pfa_repo` in your local configuration instead of downloading it twice.

```bash
ROOT='/mnt/storage/home/aj0486@students.ad.unt.edu'
cd "$ROOT/ontologue_unified"
PATCH=/absolute/path/Ontologue_Competitive_Stage
cp -n "$PATCH"/scripts/{competitive_stage.py,run_competitive.sh,setup_competitive.sh,goalpha_demo.sh} scripts/
cp -n "$PATCH/configs/competitive.yaml" configs/
bash scripts/setup_competitive.sh
```

Confirm `configs/competitive_local.yaml` has the actual PFA IA and OBO paths from the site configuration. The prepared manifest and IA hashes must match. `setup_competitive.sh` does not install packages or fetch large pretrained weights. If native import fails, fix that dependency before embedding. `PYTHONPATH=. python -m unittest discover -s "$PATCH/tests" -v` runs the local utility tests.

```bash
set -o pipefail
mkdir -p runs
CUDA_VISIBLE_DEVICES=0 bash scripts/run_competitive.sh \
  configs/competitive_local.yaml runs/data-site-stage \
  runs/competitive-cache runs/competitive-esm650-01 esm650 cuda \
  2>&1 | tee runs/competitive-esm650-01.console.log
```

This first executes a native-source preflight (PU loss/gradients, PFA scorer perfect-label check, executable checks), then caches full train/validation embeddings and fits both objectives. This will be a real full-data run, not a 512-row pilot. Embeddings may be reused for subsequent heads; a partial unsealed `.npy` is rejected and must be removed or moved aside before retry. A new output path is required for each fit. The cache stores about 0.5 GiB for ESM650 train means alone, plus temporary arrays/model weights; plan additional space for predictions, official evaluation and checkpoints. Length-bucketed padded token budget is 4096; reduce it if the pretraining extraction encounters OOM. Changing token budget after a successful fit invalidates the locked config for audit. This stage is single-GPU per process; separate encoders can run on separate GPUs/cache keys after checking capacity. CPU bootstrap and native DIAMOND use configured threads. No guarantee of wall time.

Read `runs/competitive-esm650-01/{metrics.json,history.json,selection_lock.json}` and `official/evaluation_*.tsv`. If gate fails, **do not open audit**. A failing baseline comparison is evidence to abandon this candidate, not tune on audit. Optional same-scale ESM35 and ProtT5 controls use the same script with other encoder keys and distinct outputs. If comparing them, select the encoder using development evidence **before** audit. Multiple seeds can be run as separate configs with the same cache; the initial seed is 17, not a replicated result. A final model requires a predeclared replicated protocol.

## Locked audit (only after selection; do not run each encoder against audit)

```bash
export PYTHONPATH="$PWD"
FIT=runs/competitive-esm650-01
python -u scripts/competitive_stage.py --config configs/competitive_local.yaml \
  --prepared runs/data-site-stage --cache runs/competitive-cache --encoder esm650 \
  --stage audit-embed --fit "$FIT" --device cuda
python -u scripts/competitive_stage.py --config configs/competitive_local.yaml \
  --prepared runs/data-site-stage --cache runs/competitive-cache --encoder esm650 \
  --stage confirm --fit "$FIT" --out runs/competitive-audit-01 --device cuda
```

Audit checks checkpoint hashes, feature identity, original feature manifests, selection, config and source file, with no fitting. Require positive lower CI for selected-vs-sharp fixed F before proceeding. The official CAFA tables report oracle Fmax descriptively; don't tune using them. Save compact JSONs/logs/official tables; leave large prediction exports and features on workstation. Do not claim SOTA from this internal audit.

## Native GOAlpha — execute on a second GPU or separate job if resources permit

The original CAFA6 implementation (https://github.com/ZhuLab-Fudan/GOAlpha) is pinned at `5d4f035d5033522095bab9f1f7f0794a45b4d9b0`. The original code expects the external `CAFA6_model.tar.gz` (https://huggingface.co/Hancheng98/goalpha). Check available storage before downloading and extracting; resolve/record the HF revision before download, record archive SHA256, and retain the release manifest. Docker and GPU access required by supplied demo script; adapt to approved Apptainer workflow if Docker unavailable, not tested here.

```bash
# Resolve immutable revision with huggingface_hub before downloading:
REV=$(python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("Hancheng98/goalpha").sha)')
echo "$REV"
mkdir -p "$ROOT/goalpha-model"
hf download Hancheng98/goalpha CAFA6_model.tar.gz --revision "$REV" --local-dir "$ROOT/goalpha-model"
sha256sum "$ROOT/goalpha-model/CAFA6_model.tar.gz"
tar -xzf "$ROOT/goalpha-model/CAFA6_model.tar.gz" -C "$ROOT/goalpha-model"
bash scripts/goalpha_demo.sh vendor/competitive/GOAlpha \
  "$ROOT/goalpha-model/CAFA6_model" runs/goalpha-demo-01
```

Demo only: output `result.txt` and component results. Do not score it as a new matched benchmark. Do not run concurrently with GPU training unless devices are isolated (demo Docker script defaults to all GPUs; change to the available device in your approved runtime). Archive training cutoff and data provenance remain to be audited. To compare GOAlpha, BioReason-Pro 2, GO-GPT v2, SPROF-GO and original F1-650M, use a predeclared independent temporal benchmark with matched information access; do not use GOAlpha's modern reference resources on the 2023 historical test and claim temporal fairness. Use original PFA `forecast_train.py` rather than rewrite the successful dated annotation-forecast arm (the original training data and checkpoints are required). The old BioReason-Pro test and Fresh24 have already been inspected repeatedly; descriptive comparisons only.

## Verification and limitations

Local CPU utility tests cover residue windows, sparse labels, fallback, exact histogram AP/AUC vs scikit-learn, bootstrap F math, input-width adapter contract using a double, cache tamper rejection. Syntax checks passed. The original remote PU-GO and PFA classes have been source-inspected, not executed in this container; the actual native preflight runs on your workstation. Real 650M embedding extraction, GPU training, DIAMOND, official CAFA evaluation, Docker GOAlpha and full end-to-end integration remain untested here. No fabricated performance scores. This is a competitive baseline stage, not a new final biological model. Site, structure, conservation, text-to-text and functional-evolution investigations remain in the research ledger; no new site auxiliary head is active. No independent agents were dispatched. A new biological contribution and genuine independent SOTA superiority still need evidence.
