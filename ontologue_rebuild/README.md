# Ontologue — controlled reconstruction

Research implementation of hierarchy-consistent protein function prediction with a protected homology reference. **Not SOTA.** Real ESM, DIAMOND, MMseqs2, HF data, T5 and official CAFA execution require an online environment and have not been run here. The local CPU fixture is a software check with deliberately fictional labels and sequences, not biological evidence. See `docs/RESEARCH.md` and `docs/DATA.md`.

## Run

Python 3.10+ with PyTorch, NumPy, SciPy, scikit-learn and PyYAML is sufficient for the local smoke path. Real mode additionally needs Transformers, Datasets, PEFT, SentencePiece, cafaeval, MMseqs2 and DIAMOND. Install appropriate CUDA PyTorch on your cluster first; `pip install -r requirements.txt` installs Python dependencies (version ranges, not a fully locked environment).

```bash
python -m unittest discover -s tests -v
bash scripts/run.sh configs/smoke.yaml runs/smoke-01
```

Real run, from repository root. Set exact 40-character Hugging Face revisions (copy from the dataset/model commit history); download the historical GO OBO and IA independently. If credentials are required, authenticate locally with `hf auth login`; never commit or share a token. Use an absolute storage path. The optional T5 revision is needed only for `instruction`.

```bash
export ONTOLOGUE_DATA=/absolute/storage/ontologue/data
export HF_HOME=/absolute/storage/ontologue/hf-cache
export GOGPT_REVISION=YOUR_PINNED_COMMIT_SHA
export BIOREASON_REVISION=YOUR_PINNED_COMMIT_SHA
export ESM_REVISION=YOUR_PINNED_COMMIT_SHA
export T5_REVISION=YOUR_PINNED_COMMIT_SHA
bash scripts/run.sh configs/full.yaml /absolute/storage/ontologue/run-01 develop
# Inspect confirmation.json, history.json, evidence_coverage.json, lock.json first.
# Optional text-to-text comparator; it never reads the external benchmark.
bash scripts/run.sh configs/full.yaml /absolute/storage/ontologue/run-01 instruction
# External descriptive evaluation only after locking development decisions.
bash scripts/run.sh configs/full.yaml /absolute/storage/ontologue/run-01 external
```

The same YAML must be used for external scoring. A run directory cannot be silently overwritten. A failed external run leaves its directory; keep it as an audit record, do not silently rerun after seeing results. For a new external dataset use a preregistered config before development. No implicit test access in development. `configs/full.yaml` is a proposed configuration, not a verified historical GO-GPT dataset revision or official benchmark reproduction.

## Execution path

`main.py` -> `Ontology` / `load_proteins` -> grouped split -> `EvidenceTable` -> `Vocabulary` -> `FunctionPredictor` and `Trainer` -> `HomologyTransfer` -> `TransferPolicy` -> confirmation -> lock -> separately requested external report. The optional `GOInstructionDecoder` is an actual teacher-forced SFT implementation, not wired into the calibrated scoring branch. Frozen mean embeddings are cached in memory within a process; no stale across-run cache. MMseqs/DIAMOND use configurable CPU threads; current PyTorch implementation is single GPU, not distributed or multi-GPU. Full-scale profiling and DDP are not completed.

The internal metrics use a coarse 0.05 threshold grid and training-supported vocabulary; they are explicitly not official CAFA metrics. External CLI receives raw gold IDs (including out-of-vocabulary IDs where the ontology supports them), and separate internal reports expose OOV counts. Use official CAFA results for claims. Accuracy and MCC treat unobserved labels as negatives for scoring only; GO annotations are incomplete.

## Design limits

The model is a conservative experimental baseline. It does not guarantee improvements; it can select zero learned weight. Prior retrieval rule was reimplemented, not copied from PFA or proven bit-identical. The data joins consume curated sidecars; actual database download/mapping, residue auxiliary losses and external baseline imports are not completed. Per-residue global attention is an optional ablation; `FunctionPredictor.explain` computes term-specific window occlusion, not a causal explanation. The instruction comparator and real environment paths are not runtime-tested here. No formal claim of new PEFT technique, biological breakthrough or SOTA is made. See the decision ledger for experiments needed before publication.
