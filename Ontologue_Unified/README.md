# Ontologue Unified — Phase I research workspace

A cumulative, configuration-driven research implementation, **not a validated SOTA predictor**. It preserves earlier study archives and the native HiGO-R2 interface, and provides a data-first, controlled residue-supervision pilot and a competitive evaluation interface. See [research decisions](research/RESEARCH.md) and [historical results](research/history.tsv) before running. Original goal.md is not modified. The public website is out of scope.

## 1. Verify software (CPU, no model/data downloads)

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
bash scripts/smoke.sh
```

The smoke data are artificial plumbing fixtures, not biological training augmentation. `verification/` contains the actual execution logs. Negative synthetic metrics are retained; they do not validate biology. The real GPU, MMseqs, DIAMOND, HF, native comparator and official CAFA paths were not executed in the authoring environment. Previous Phase I evolutionary panel code is retained under `evo/`.

## 2. Recover original source and pin dependencies

Run from repository root. Use a new run directory each time.

```sh
pip install -r requirements-real.txt
bash scripts/run.sh configs/research.yaml registry runs/source-registry --fetch
python scripts/resolve_revisions.py configs/research.yaml configs/local.yaml
```

`registry --fetch` uses Git, not bundled source copies; checkouts require network, and LFS data or checkpoints may need separate recovery. Existing local checkouts may be placed at `upstream/<registry key>`, with exact matching commits. Never delete your original PFA, ProteinGO or Ontologue trees. Recover their large data/checkpoints separately. Native commands run in those checkouts and may create new output/cache files there. `legacy/` preserves prior ZIPs. `registry` writes a complete tracked-file inventory and the three exact original requirement documents if checkout succeeds. No HF token is needed for public assets unless their access policy changes; for authenticated assets use local `hf auth login`, not a pasted token. Pin actual historical dataset revisions if known; resolving current revisions is not proof of temporal correctness.

## 3. Prepare data, before touching the model

Fill `configs/local.yaml`: historical GO-basic OBO, IA file, archived GAF and corresponding sequence FASTA with release dates and SHA256, the three evidence sidecars. Use actual published archives with documented dates. The default dates are proposed historical cutoffs, not a verified dataset snapshot. GO-GPT and BioReason-Pro test split names should be checked against the pinned dataset revision. For local exports use JSONL (`protein_id`, `sequence`, `go_ids` array; optional original metadata and `length`) and SHA256. Verify schemas before running. Do not join by ambiguous protein name. This code deliberately does not silently ingest BioReason SFT/RL or contemporary UniProt labels; their exact provenance and reconciliation remain a required data-engineering task.

For each channel, provide one JSONL record per canonical protein, matching the exact sequence SHA256. A row has `protein_id`, `sequence_sha256`, `reference`, `payload`. Supply a hash, source name, release date in YAML. Mapped evidence records can be converted via:

```sh
PYTHONPATH=. python scripts/build_sidecar.py structure mapped_structure.jsonl structure.jsonl --release YYYY-MM-DD --source-name 'archived mapped structure source'
PYTHONPATH=. python scripts/build_sidecar.py conservation aligned_msa.jsonl conservation.jsonl --release YYYY-MM-DD --source-name 'archived aligned reference database'
PYTHONPATH=. python scripts/build_sidecar.py sites mapped_sites.jsonl sites.jsonl --release YYYY-MM-DD --source-name 'archived curated site source'
```

Input records all require `protein_id`, `sequence`, `reference`. Structure additionally requires `coordinate_sequence` (identical canonical sequence) and `coordinates` (one `[x,y,z]` C-alpha coordinate or `[null,null,null]` per residue). Conservation requires `aligned_query` and `aligned_homologs` (list of equally long aligned strings; query without gaps must match). Sites require `coordinate_sequence`, `active_site_positions`, `ligand_binding_residues` (1-based). Outputs contain exactly the original five requested columns across the three sidecars: sparse observed `residue_distance_matrix`, `residue_contact_map`, `residue_conservation_scores`, `active_site_positions`, `ligand_binding_residues`. Sparse structure distances are sampled, not a complete dense matrix. Conservation is unweighted normalized Shannon entropy with minimum 3 observed homologs, not native ConSurf. Curate chain mapping, confidence, reference dates, deduplicate and reweight aligned sequences upstream; these utilities are not database downloaders. No assumption that unmapped positions or missing sites are biological negatives.

Install MMseqs2 and DIAMOND in your environment. Generate and verify development splits:

```sh
bash scripts/run.sh configs/local.yaml cluster runs/clusters
```

Set `data.groups`, `data.partitions`, `data.split_lock` to the generated files under `runs/clusters`. Cross-partition searches fail closed if detected high-coverage matches remain; repair clustering upstream rather than bypassing this. The search is heuristic, not a guarantee of family independence. Fill SHA256 using `sha256sum <file>`. Then:

```sh
bash scripts/run.sh configs/local.yaml prepare runs/data
```

Inspect `quality.json`, `manifest.json`, source counts, coverage, unmatched evidence and GAF verification. All minimum evidence channels must pass; zero or null fields do not count as actual auxiliary supervision during training. Missing labels are not verified negatives. Exact sequences in different accessions are kept in the same partition; evaluate multiplicity bias later. Historical test nonoverlap is retained for descriptive comparison only. Do not fit to it. The code restricts labels to archived GAF-supported pairs by default; that deliberately changes the historical reference and requires matched re-scoring. Use the original native reference to reproduce published historical runs.

## 4. Pilot: smallest useful live model experiment

```sh
bash scripts/run.sh configs/local.yaml pilot runs/pilot --prepared runs/data
```

Default caps: 512 train, 96 validation, 96 audit, 2 epochs, one seed. Length cap 1022; no truncation, explicit exclusion. These are engineering/feasibility settings, not a performance experiment. Coverage may be too low for a sampled auxiliary arm, in which case the run stops instead of quietly dropping it. Choose a representative evidence-covered sample protocol before training, or increase the preregistered cap. Five arms: frozen mean, q/v rank-8 LoRA mean, LoRA GO-local, LoRA GO-local with biological auxiliary losses, positional-shuffled supervision. Sharp HiGO-R2-style vote and frequency scored in the same run. This is not native TRIV-3 or full HiGO-R2. Frozen and trainable models are fed token-budgeted mini-batches; no full-dataset autograd cache. Logs contain per-batch losses, gradient norm, lengths and parameter counts. Local readout maps are not causal attributions. No real GPU memory profile is available here; set token budget conservatively and inspect logs before increasing. Do not parallelize GPU jobs until memory/disk capacity is measured.

`metrics.json` is development validation only. For a predetermined selected experiment, one locked internal audit:

```sh
bash scripts/run.sh configs/local.yaml confirm runs/audit --prepared runs/data --pilot-dir runs/pilot --method lora-local-biological-17
```

This is an example method name, **not a preselected winner**. Select on the validation plan, not on audit scores; run one confirmation. The lock checks configuration, prepared manifest, source and checkpoint hashes. Bootstrap intervals are exploratory, not multiplicity-corrected; internal metrics are not official CAFA. To test the biological hypothesis compare real vs shuffled and no-aux on matched seeds, with single-channel ablations before full runs. The audit CLI currently compares selected model to sharp-vote and frequency, not to both learned controls; a multiarm paired audit is still needed before claiming auxiliary improvement. No automatic SOTA loop.

## 5. Native reference, competitive comparison, and evolutionary evidence

Recover original PFA data paths and checkpoints in its verified checkout, then configure native args and run:

```sh
bash scripts/run.sh configs/local.yaml native runs/higo-parity --method HiGO-R2-self-test
bash scripts/run.sh configs/local.yaml native runs/higo-native --method HiGO-R2
```

Original PFA `cafa6.predict_r2` performs full native inference; the self-test requires original predictions and checkpoints. The matched pilot sharp-vote formula is not the original full system. Recover the PFA 650M forecasting ensemble, native TraceGO, native SPROF-GO, GO-GPT, BioReason-Pro and other comparators with exact original code/data and versioned outputs. There is no native adapter for every historical model yet.

Configure `evo.goalpha` with official repo commit, HF model archive SHA and revision, content-addressed Docker image, prepared input sources, and FASTA. `goalpha-plan` generates a command; inspect it before execution. Docker availability/offline dependencies not verified here. Never assume a modern checkpoint is clean for an older benchmark.

```sh
bash scripts/run.sh configs/local.yaml goalpha-plan runs/goalpha-plan
# Inspect the generated plan.json and run_goalpha.sh; execute on a suitable host.
bash scripts/run.sh configs/local.yaml matched-audit runs/official-audit
```

The audit requires full prediction files, exact hashes and independently recorded row/protein counts, shared truth/FASTA/ontology/IA, and `cafaeval` CLI installed. Adapt native exports to three-column protein, GO, score without altering scores. If old exports are truncated, regenerate from the original run. Use same cutoff and information-access track for SOTA claims. The official audit does not independently validate model training data.

The `evo-prepare`, `evo-panel` and `evo-evaluate` stages retain the previous positive/explicit NOT divergence experiment; see `legacy/Ontologue_Evo_Phase1.zip` README for archived GAF, family, BTOP and site schema/aligner commands. `evo-prepare` uses `evo.data`; `evo-panel --prepared ... --hits ... --baseline ...`; `evo-evaluate --prepared <panel-dir>`. No phylogenetic transition model or competitive posterior update is implemented yet.

## 6. Claims and limitations

Real data/GPU training, complete historical data recovery, all 79 bibliography items and all top-ten CAFA6 solutions, raw data mapping, native comparator inference, independent temporal test, distributed execution, full original seven-stage optional technique suite and final model remain incomplete. Never interpret fixture or validation gains as SOTA. The source audit recovered important prior results but not all workstation experiments. No private credentials required for this artifact. The project is not an app and does not modify original remote repositories.
