# Ontologue site-supervision stage

A small orchestration helper for the existing **repaired** Unified repository. Do not replace your repository, reinstall Pilot Repair, or rebuild the partitions. The helper checks the repaired `pilot.py`, `model.py` and `sampling.py` hashes against the successful uploaded run. It does not modify source modules. It uses the existing data preparation and training implementation. Use the same environment as the previous GPU run.

From the Unified root (replace the helper path with the extracted location):

```bash
ROOT='/mnt/storage/home/aj0486@students.ad.unt.edu'
cd "$ROOT/ontologue_unified"
export PYTHONPATH="$PWD"
HELPER=/absolute/path/Ontologue_Site_Stage/site_stage.py
ARCHIVE="$ROOT/ontologue_pilot_repair/runs/archives_out/archive_config.yaml"
python "$HELPER" configure --archive-config "$ARCHIVE" \
  --loss-config configs/loss_control.yaml --out-config configs/site_stage.yaml
bash scripts/run.sh configs/site_stage.yaml prepare runs/data-site-stage
python -u "$HELPER" run --config configs/site_stage.yaml \
  --prepared runs/data-site-stage --original-prepared runs/data \
  --out runs/site-stage-01 2>&1 | tee runs/site-stage-01.console.log
PYTHONPATH=. python -u scripts/full_reference.py --config configs/site_stage.yaml \
  --prepared runs/data-site-stage --pilot-dir runs/site-stage-01 \
  --out runs/site-stage-full-reference 2>&1 | tee runs/site-stage-full-reference.console.log
```

Use `set -o pipefail` in Bash if capturing logs with `tee`. The configuration step refuses to overwrite an existing config. The run stages also refuse existing output directories. For a failed partial run, keep the logs and choose a fresh output directory; do not erase previous evidence.

## Interpretation

The three mean-readout arms use identical selected training accessions, original supplied GO-GPT labels, validation accessions, initialization seed and schedule. A minimum of 512 site-supervised training proteins are selected from eligible train rows, then filled to 4,096. This deliberately enriches the training sample; it is not a representative full-data benchmark. The 512 validation proteins are sampled independently of site availability. The selected sample excludes long proteins using the existing 1,022 residue limit. The `archive_config.yaml` annotation filter is explicitly changed to **report verification without replacing supplied labels**. This is a controlled development experiment, not a fully curated label resource. The helper checks train/validation accessions, sequences, groups and labels against the original prepared dataset before training. Structural and conservation channels remain zero-weight. The aligned and position-shuffled arms use the same auxiliary weight (0.005); the value is a proposed starting choice, not optimized. The site objective is conditional localization, not evidence of GO-specific causality. Logs show GO/auxiliary losses and gradient norms. `site_stage_report.json` records exposure and point deltas; the proposed exploratory acceptance gate is +0.005 IA-Fmax versus both controls. No statistical superiority claim follows from this point gate. Full-reference output compares against all eligible development training references, not the native full HiGO-R2 model; vocabularies differ, so in-vocabulary metrics are not strictly matched. Do not use the old `confirm` stage on these checkpoints: it would reconstruct a different training sample. A dedicated locked confirmation adapter is required after model selection.

## Return compact outputs

`runs/data-site-stage/quality.json`, `runs/data-site-stage/manifest.json`, `runs/site-stage-01/{site_stage_report.json,metrics.json,selection.json,pilot_lock.json,*history.json,status.json}`, `runs/site-stage-full-reference/{metrics.json,status.json}`, and both console logs. Keep complete checkpoints and prediction files on the workstation. No need to upload large FASTA/DB files again.

## Local verification

The helper's configuration merge was tested with the real uploaded YAML structures and substitute fixture file paths, and a corrupted FASTA was rejected. The 32-training/12-validation software-fixture run passed; aligned and shuffled arms had identical exposure. Neither beat the plain arm on the fixture. No actual archive preparation or real GPU training was performed in this environment. Full-reference evaluation was already exercised by the user's earlier real run, but not on the new sample. The native competitive models and independent SOTA assessment remain pending.
