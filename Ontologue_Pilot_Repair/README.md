# Ontologue Unified — diagnostic repair

This is an overlay for the existing Unified repository, not a replacement repository. It targets the exact `pilot.py` hash recorded in the uploaded real run. The locally modified `data.py` and `split.py` are intentionally untouched. Keep the original pilot and audit artifacts immutable; do not attempt confirmation of old checkpoints with modified source.

## 1. Install from the existing Unified root

```bash
unzip /path/to/Ontologue_Pilot_Repair.zip -d /path/to/repair
python /path/to/repair/Ontologue_Pilot_Repair/scripts/install_patch.py "$PWD"
```

The installer checks the original pilot SHA256, backs it up, and refuses to overwrite existing repair files. Use the existing Python environment. The patch defaults to the original objective unless the new options are enabled.

## 2. CPU-dominated full reference comparison (no neural training)

```bash
PYTHONPATH=. python scripts/full_reference.py \
  --config configs/local.yaml --prepared runs/data \
  --pilot-dir runs/pilot --out runs/pilot-full-reference
```

Run on the same host/environment (original config requires CUDA availability, though this stage does not perform neural inference). This reuses exactly the original validation accessions and all eligible labeled development training records, including long sequences for retrieval. The original 512-record training sample is not the reference limit. It checks the original pilot artifact hashes and prepared data manifest. It reports the reimplemented sharp vote and frequency baselines on the expanded vocabulary; these are not native HiGO-R2/official CAFA metrics. DIAMOND hit parameters retain the original pilot settings. This path was syntax-checked, not run against the real database here.

## 3. Low-cost objective control (optional, after reference result)

```bash
python /path/to/repair/Ontologue_Pilot_Repair/scripts/configure_control.py \
  configs/local.yaml configs/loss_control.yaml
bash scripts/run.sh configs/loss_control.yaml pilot runs/loss-control --prepared runs/data
```

Keep the same seed, sample and schedule. Three arms: frozen mean, LoRA mean, LoRA local. The control includes all batch positive terms deterministically, samples remaining terms uniformly, weights sampled loss by inverse inclusion probability, and normalizes by the full observed-aspect weight mass. It estimates the full-vocabulary observed-label BCE conditional on a minibatch, not biological truth and not PU-GO. Unknowns in annotated aspects have weight 1 in this control; wholly unannotated aspects are masked. A small classifier initialization and prevalence-based intercept are also enabled. Because this is a bundled control, separate these two changes in factorial ablations if useful. The hierarchy penalty remains sampled and is not importance corrected. It is not a calibration guarantee. A complete vocabulary, length handling, stronger encoder and genuine biological sidecars remain separate research steps.

## 4. Return only compact evidence

`runs/pilot-full-reference/{metrics.json,status.json,diamond/hits.tsv}` and `runs/loss-control/{metrics.json,*history.json,pilot_lock.json,status.json}` plus console logs. Preserve the real audit untouched. No external/SOTA claim is permitted.

## Verification

Nine CPU tests passed (six original and three sampler tests). A fixture prepare/pilot/confirm run with the corrected objective completed. The fixture remains weaker than sharp retrieval, and is a software test only. No real GPU run or full-reference DIAMOND search was executed here. Original requirements, source registry, data and split code are not replaced.
