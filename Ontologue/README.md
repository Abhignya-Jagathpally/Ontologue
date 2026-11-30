# Ontologue — evolutionary evidence routing for hierarchical protein function prediction

**Research question:** Can a GO-term-conditioned model recover observed functional annotations missed by evolutionary transfer without degrading reliable homology predictions?

This repository replaces the fixed-aspect mixing policy in the previous reconstruction. It retains the HiGO-R2-style vote and introduces an independent ESM2 sequence expert, GO graph-informed residue pooling, an auditable term-specific router, monotonic post-closure calibration, and a development safety veto. The final pipeline can deploy a simpler baseline when the candidate fails. EIHR-PROT (2026) is direct prior art: term-level routing is a hypothesis, not a proven novelty or SOTA result.

## Verification and limitations

The included `verification/run.log`, `metrics.json`, `safety_audit.json`, `routing_diagnostics.json`, and checkpoints are **synthetic CPU software verification**. 1,008 artificial proteins, nine fictional GO terms, five disjoint cohorts. The final audit has 192 records: 65 no-hit, 57 remote/intermediate hits, 70 covered close hits. Eleven unit tests pass. The router ties the stronger global mixture at locked thresholds; it is **rejected in MF, BP and CC**. The initial unsuccessful architectural run is preserved in `verification/initial_attempt` (results and config, not its full source). See `docs/RESEARCH.md` for interpretation and preregistered experiments.

No real dataset training, ESM2 extraction, DIAMOND/MMseqs2 execution, official CAFA invocation, multi-GPU benchmarking, or SOTA claim was completed in the authoring environment. The full path is implemented but not integration-tested with real dependencies. The input fixture is not a scientifically valid family split; family-like similarities across synthetic cohorts are deliberate to exercise the code. Do not use its numbers in a paper.

## Layout

```
main.py                      orchestration, immutable experiment lock
configs/                     smoke and full YAML
ontologue/
  data.py, partition.py      protein records, cluster-based splits
  ontology.py                GO parser, vocabulary, ancestor closure
  model.py                   encoder abstraction / frozen ESM2 / fixture
  sequence.py                disk residue store, GOFunctionHead
  training.py                masked annotation loss, hierarchy penalty
  retrieval.py               DIAMOND + HiGO-R2-style weighted vote
  routing.py                 term-level router and strong baseline mixtures
  calibration.py             monotone per-aspect score calibration
  audit.py                   safety decisions and routing diagnostics
  metrics.py, report.py      internal metrics, cluster bootstrap, CAFA export
  benchmark.py               matched external prediction adapter
  evidence.py                optional accession/sequence verified joins (audit only)
scripts/                     shell runner, revision resolver, ablation configs
tests/                       synthetic stress fixture and unit tests
verification/                executed logs, decisions, metrics, CPU checkpoints
docs/                        methodological contract, data and benchmark protocol
```

## 1. Local verification

Use Python 3.10+ and a clean virtual environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-core.txt
python -m unittest discover -s tests -v
bash scripts/run.sh configs/smoke.yaml runs/smoke-01
```

The run directory and its adjacent console log must not exist. Rerun using a new directory. The smoke fixture is already included; `python tests/make_fixture.py` deterministically regenerates it. Do not use smoke checkpoints for real proteins.

## 2. Real data setup

Install CUDA-compatible PyTorch for the machine, then `pip install -r requirements.txt`. Install the `diamond` and `mmseqs` command line programs; check `diamond version`, `mmseqs version`, and `cafaeval -h`.

```bash
export ONTOLOGUE_DATA=/absolute/path/to/versioned_data
export HF_HOME=/absolute/path/to/hf_cache
# Inspect the chosen annotation release, then supply its actual ISO date.
export ANNOTATION_CUTOFF=YYYY-MM-DD
python scripts/resolve_revisions.py > revisions.sh
cat revisions.sh
source revisions.sh
```

The revision resolver queries current public commit hashes, not scientific validity. Review those commits and the annotation provenance before using them; keep `revisions.sh`. Set the actual cutoff, not the literal placeholder. The OBO and IA files must be compatible and named `go-release.obo` and `ia.tsv` under `ONTOLOGUE_DATA`, or edit the configuration. Required IA weights are checked, not silently replaced by zeros. See `docs/DATA.md`.

## 3. Pilot first (10,000 proteins)

```bash
python scripts/configure.py --pilot 10000 --out configs/pilot.yaml \
    --shared-cache /absolute/path/to/ontologue_cache
bash scripts/run.sh configs/pilot.yaml runs/pilot-01
```

This explicitly samples 10,000 cleaned development proteins, before clustering; it never opens the external data. The pilot mode cannot launch the external benchmark. Inspect `history.json`, `router_history.json`, `metrics.json`, `routing_diagnostics.json`, and `safety_audit.json` before committing to the full run. A pilot can reject a bad architecture; it cannot establish a positive SOTA claim.

## 4. Full development, then locked external evaluation

```bash
python scripts/configure.py --out configs/production.yaml \
    --shared-cache /absolute/path/to/ontologue_cache
bash scripts/run.sh configs/production.yaml runs/ontologue-01 develop
# Only after checking the audit; no code, input or policy changes after locking:
bash scripts/run.sh configs/production.yaml runs/ontologue-01 external
```

The BioReason-Pro test has been examined in prior project history; this evaluation is descriptive. A genuinely untouched temporal benchmark is required for final claims. Configure it before locking a new real experiment. Use a versioned local JSONL `data.external.path` with `protein_id`, `sequence`, `go_ids` if a fresh benchmark is available. Set `min_external_rows` to the preregistered expected count. The code does not create an unseen temporal benchmark automatically.

The external stage verifies source/config/model/ontology/IA hashes and the development content fingerprint before opening external data. Native prediction files and ground truth are passed to CAFA-evaluator. Internal metrics are vocabulary-projected; official evaluation retains known ontology terms outside the trained vocabulary. An accession/exact-sequence-nonoverlap subset is evaluated separately. No fine-tuning or calibration occurs in external mode.

## 5. Controlled ablations

Generate separate YAMLs, keeping the same seed, data and cache. Each example is a separate new run directory. For an independent real replication, use a different seed, but do not treat multiple configurations' external results as fresh tests.

```bash
python scripts/configure.py --base configs/production.yaml --protein-gate --out configs/coarse.yaml
python scripts/configure.py --base configs/production.yaml --no-graph --out configs/no_graph.yaml
python scripts/configure.py --base configs/production.yaml --mean --out configs/mean.yaml
python scripts/configure.py --base configs/production.yaml --no-masked-view --out configs/natural_only.yaml
python scripts/configure.py --base configs/production.yaml --no-protection --out configs/no_protection.yaml
python scripts/configure.py --base configs/production.yaml --remote --out configs/remote.yaml
bash scripts/run.sh configs/coarse.yaml runs/coarse-01
```

The coarse gate is a **matched internal ablation**, not EIHR-PROT reproduced. Obtain native EIHR-PROT predictions separately. The remote configuration changes clustering to 30% identity, deliberately making close-homologue safety support sparse; expect the safety gate to reject routing if required strata are absent. Use its candidate metrics as a separate remote-generalization diagnostic. The `mean` variant disables attention and max-pooling but retains local projection and graph options. `--no-graph` disables term message passing, not final hierarchy constraints.

`ResidueStore` caches frozen per-residue features as float16 using sequence hashes, an encoder revision, and offsets; sequence head training does not rerun the PLM each epoch. An optional shared cache can be reused across runs with the same sequence set and encoder. Build it once before launching parallel ablations; the builder refuses incomplete caches. The manifest validates coordinates and size, not a full bytewise checksum of the cache. Protect it as a read-only research artifact after creation. DIAMOND/MMseqs2 CPU threads and PyTorch threads are configurable. Multi-GPU DDP is not implemented; independent ablations can be assigned to separate GPUs with `CUDA_VISIBLE_DEVICES` after cache creation. Full-scale memory and timing have not been profiled.

## 6. Outputs and scientific boundaries

- Raw HiGO-R2-style homology, frequency, calibrated sequence, fallback, global mixture, candidate router, and deployed Ontologue are distinct methods.
- Router rejection is a valid result. Never rename the selected baseline as evidence for the proposed novelty.
- Calibration is against observed annotations, not true complete biological function. Missing aspect supervision is masked; unobserved terms in an annotated aspect remain weak negatives in the sequence loss. The gate/calibration use observed annotation log loss, not a formal PU estimator.
- Residue attention is the attribution of the attention component, not a complete explanation of the score. Embedding-window occlusion does not re-encode a mutated sequence. Validate attribution experimentally with independent functional-site labels and sequence perturbations.
- Evidence joins are optional data audits, not live model inputs. No structure/ligand/active-site performance claim is permitted.
- The synthetic fixture exercises full-coverage hits only; bilateral partial coverage and missing-aspect transfer are covered in unit tests.
- The full GO term universe is not a zero-shot target: the vocabulary is restricted to terms observed in training plus ancestors.

See `docs/RESEARCH.md`, `docs/DATA.md`, and the verification records for the exact protocol and negative results.
