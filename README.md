# Ontologue

Protein function prediction from sequence: a frozen (optionally LoRA-adapted)
ESM2 encoder feeding a bidirectional instruction-tuned text-to-text head that
predicts Gene Ontology (GO) terms from an amino-acid sequence, and can be
queried the other way (GO terms -> candidate sequence/description) via
nearest-neighbor retrieval. This is the Phase I rebuild of a longer-running
research program (see `goal.md` for the original brief): two prior repos,
`PFA` and `Ontologue-PK`, ran a large number of architectures and tricks to
failure over several months, and this repo exists to re-implement the
problem cleanly, reuse only what those repos proved works, and avoid
everything they already showed doesn't -- see `research_workspace/
GUARDRAILS.md`. Every model here is benchmarked against a frozen mean-pool
baseline and a trivial top-k baseline (TRIV-3) in the same run, on the same
data, before any result is treated as meaningful.

## Quick start

```bash
source scripts/env.sh                        # activates the project venv + puts mmseqs2 on PATH
python main.py --config configs/base.yaml    # fast plumbing check: 200-row cap, NOT a real run
python main.py --config configs/full.yaml    # real run: full datasets, no row cap
```

`configs/base.yaml` caps both splits at 200 rows (`debug_max_rows: 200`) purely
to exercise every stage quickly; its numbers are never a result.
`configs/full.yaml` uses the complete datasets (~120k train / ~8.6k test rows
before cleaning) and is the config whose numbers belong in `RESULTS.md`. It
also uses a larger `train.batch_size` (256 vs. 8) since encoding ~130k real
sequences at batch size 8 would be needlessly slow, and
`pipeline/feature_extraction.py` caches each split's embeddings to disk
(keyed by encoder checkpoint + split content, under
`ontologue_phase1/cache/`) so re-running a full-scale config doesn't
recompute ~130k ESM2 forward passes every time.

`scripts/env.sh` does not create anything -- it activates a venv that
already lives at `/mnt/storage/home/aj0486@students.ad.unt.edu/
ontologue_phase1/venv`. The venv, pip cache, HuggingFace cache, datasets,
and run outputs all live on `/mnt/storage`, not in this repo or on the home
disk, because the home disk is close to full (~21GB free) while `/mnt/
storage` has ~4TB free. Dependencies are listed in `requirements.txt` for
reference; the venv on `/mnt/storage` is the one actually used.

Requirements to run it:
- Two H100 GPUs (this machine has 2x H100 96GB). The encoder and decoder
  are both small in the current config, so this is headroom, not a hard
  minimum, but the config and code assume CUDA is available.
- Network access to the HuggingFace Hub, to pull:
  - `wanglab/gogpt-training-data` (train)
  - `wanglab/bioreason-pro-test-data` (test)
  - `facebook/esm2_t12_35M_UR50D` (encoder backbone)
  - `google/flan-t5-small` (decoder / instruction head)

Output artifacts (checkpoints, metrics, logs) are written under
`cfg["train"]["output_dir"]`, which in `configs/base.yaml` points at
`/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/
phase1_smoke` -- outside this git repo, never inside it.

## Repo layout

```
main.py                    9-stage orchestrator; see "Pipeline stages" below
configs/base.yaml           single YAML config driving every stage
pipeline/                   the pipeline itself, one module per stage/concern
scripts/env.sh              activates the /mnt/storage venv + mmseqs2 on PATH
tests/                      currently empty
research_workspace/         design notes, guardrails, and literature reviews
goal.md                     original project brief this was built from
bib.txt                     bibliography referenced by the literature reviews
```

`pipeline/`, one line per module (each module's own docstring is the source
of truth; this just lists them):

- `config.py` -- loads and validates the YAML config that drives `main.py`; also defines the shared `log()` print helper used everywhere.
- `data_loading.py` -- loads the GO-GPT training set and BioReason-Pro test set from HuggingFace.
- `data_preprocessing.py` -- cleans the loaded datasets and splits them with a homology-aware (MMseqs2/DIAMOND identity-bin-stratified) method.
- `data_balance.py` -- reports per-GO-term class balance on the training split.
- `go_vocabulary.py` -- GO hierarchy utilities: loads the GO DAG and propagates labels along the true-path rule.
- `instruction_formatting.py` -- instruction-style text-to-text framing for both directions: seq -> GO and GO -> candidate sequence/description.
- `esm_encoder.py` -- wraps a frozen (or LoRA-adapted) ESM2 backbone for mean-pool / per-residue embeddings.
- `feature_extraction.py` -- extracts fixed, frozen-encoder mean-pool embeddings for each split.
- `feature_selection.py` -- static (non-learned) PCA-based dimensionality reduction of mean-pool embeddings.
- `model.py` -- model factory: builds `MeanPoolBaseline`, `Triv3Baseline`, the bidirectional `ForwardHead` (instruction text2text) and `ReverseRetriever` together, every run.
- `peft.py` -- decoder-side PEFT wrappers (prefix-tuning / prompt-tuning) for the flan-t5-small instruction head.
- `train.py` -- Stage 6: rebuilds the real GO-term vocabulary, trains `MeanPoolBaseline`, fits `Triv3Baseline` / `ReverseRetriever` on the training split.
- `evaluate.py` -- Stage 7: scores every available model/baseline together on the same test set, with the same metrics, in the same run.
- `auxiliary_heads.py` -- auxiliary science heads: signal-peptide / subcellular-localization classifier.
- `clustering.py` -- clustering / embedding-geometry diagnostics (UMAP, NMI/ARI/average-silhouette-width, PCA eigenspectrum), sanity-check only.
- `alignment.py` -- RAFT (Reward rAnked FineTuning) for the seq -> GO `ForwardHead`.
- `quantization.py` -- post-training int8 quantization (PTQ) of the frozen ESM2 encoder via bitsandbytes.
- `pruning.py` -- pruning interface stub; deferred entirely for Phase I.

## Pipeline stages

`main.py` runs 9 stages end-to-end, each wired to one or more `pipeline/`
modules. If a module isn't implemented yet, the stage prints a clear
"not implemented yet" line and is skipped, so the script always runs start
to finish and simply does more as `pipeline/` fills in.

1. **Load config** -- parse `configs/base.yaml` plus any `--override` flags.
2. **Seed + device** -- set the random seed, resolve the torch device.
3. **Load + preprocess data** -- pull train/test from HuggingFace, clean, split (homology-aware), report class balance.
4. **Build ESM2 encoder + extract/select features** -- build the (optionally LoRA) ESM2 encoder, mean-pool embeddings per split, apply static PCA selection.
5. **Build model** -- `model.build_model` constructs `MeanPoolBaseline`, `Triv3Baseline`, `ForwardHead`, and `ReverseRetriever` together. (The banner text also mentions PEFT/alignment/quantization/pruning per config; in the current code, encoder-side LoRA is applied inside Stage 4's encoder build, and `alignment.py` / `quantization.py` / `pruning.py` exist as standalone modules but are not yet called from this stage -- see Status below.)
6. **Train** -- fit `MeanPoolBaseline` on the real GO vocabulary, fit `Triv3Baseline` and `ReverseRetriever`.
7. **Evaluate** -- score every available model against the mandatory baselines (mean-pool, TRIV-3) on Fmax/Smin/AUPR/AUC/MCC, side by side, in one table.
8. **Auxiliary science** -- signal-peptide/localization head and UMAP/NMI/ARI/ASW clustering diagnostics, both framed as supplementary, not architecture feedback.
9. **Visualize + report** -- write out plots/summary report. Not implemented yet (see Status).

## Current status / honest limitations

What's genuinely working end-to-end today, against the real HuggingFace
datasets (not a synthetic placeholder):

- Data loading, cleaning, and MMseqs2 identity-stratified splitting (Stages 1-3).
- Frozen ESM2-35M encoding (optional LoRA q,v/r=8), mean-pool feature extraction, and static PCA feature selection (Stage 4).
- Model factory building `MeanPoolBaseline`, `Triv3Baseline`, `ForwardHead` (flan-t5-small), `ReverseRetriever` together (Stage 5).
- Training of `MeanPoolBaseline` (BCE loss) and fitting of `Triv3Baseline` / `ReverseRetriever` (Stage 6).
- Evaluation with real Fmax/Smin/AUPR/AUC/MCC and a working `cafaeval` CLI integration (gated on a configured OBO file), always reporting mean-pool and TRIV-3 side by side with any new model (Stage 7).
- Clustering diagnostics (UMAP + NMI/ARI/ASW + PCA eigenspectrum), explicitly sanity-check-only (Stage 8).
- Post-training int8 quantization of the frozen encoder (`quantization.py`): ~3.93x checkpoint size reduction, 0.9997 mean cosine similarity vs. the unquantized encoder -- implemented and verified, but not yet called from `main.py`.

What's deliberately stubbed or deferred, and why:

- **`ForwardHead` SFT is skipped in `train.py`.** No raw amino-acid sequences are threaded through `features` yet (only mean-pooled embeddings are), so there is nothing to fine-tune the instruction text2text head on. This is the main blocker for a real seq->GO result.
- **The signal-peptide/localization head (`auxiliary_heads.py`) is honestly stubbed**, for the same reason: it needs per-residue embeddings and real localization labels threaded through `features`, neither of which is there yet. It is explicitly not faked off attention weights (see Guardrails).
- **`alignment.py` (RAFT) is mechanically implemented but not wired into `main.py`.** It is also not scientifically meaningful yet, since it depends on `ForwardHead` having had a real SFT pass first.
- **Pruning (`pruning.py`) is deferred entirely.** There is no VRAM/latency bottleneck motivating it on 2x H100 96GB, and the capacity-ladder finding in `GUARDRAILS.md` (8M->3B ESM2 barely moves which architecture wins) suggests compression is unlikely to change this project's actual scientific question either.
- **Stage 9 (visualize/report) is not implemented yet.**
- **A real full-scale run now exists** (`configs/full.yaml`: 105,818 train / 12,066 val / 8,528 test rows, 3 epochs, 30,116-term GO vocabulary). TRIV-3 still edges out `MeanPoolBaseline` on test Fmax (0.1598 vs 0.1339) -- closer than at smoke scale, but the same underlying cause: an extremely imbalanced GO-term distribution that a frequency-ranked guess exploits directly. See `RESULTS.md` Section 3b for the full numbers.
- **The full-scale run also surfaced a real finding about this dataset pairing**: 97.1% of test proteins have >=80% sequence identity to a training protein, with none landing in the 30-80% range -- i.e. the identity-stratified split is measuring an almost entirely homology-memorization-dominated test set, exactly the pattern `GUARDRAILS.md` already warned about from the prior repos. Any Fmax number on this exact split should be read with that in mind, not treated as a generalization result.
- `configs/base.yaml`'s numbers (debug_max_rows: 200, 1 epoch) are a plumbing check only, superseded by the full-scale run above -- kept in `RESULTS.md` as a record, not a result.

## Guardrails

`research_workspace/GUARDRAILS.md` is a consolidated list of architectures,
features, and claims already tried and already falsified across two prior
repos (`PFA` and `Ontologue-PK`) -- months of experiments, each with a
result already known. It exists so this rebuild doesn't re-spend GPU time
re-discovering the same negative results (e.g. learned pooling/routing over
ESM2 residues, graph-based GO-term refinement, contact maps, molecular
dynamics features, several PEFT variants beyond plain LoRA q,v/r=8). Any new
design added to this repo should say explicitly which guardrail it respects
and why it expects a different outcome this time, rather than silently
re-running something already shown not to work.

## Literature

`research_workspace/literature/` holds five literature reviews, each
cross-checked against `GUARDRAILS.md` before informing any design choice in
`pipeline/`:

- `01_finetuning_transfer_instruction.md` -- full fine-tuning vs. transfer learning vs. instruction tuning (manual and automated) for ESM2-based GO prediction.
- `02_alignment.md` -- RLHF, DPO, RLAIF, and RAFT, and why RAFT is the one implemented first here.
- `03_peft.md` -- LoRA, QLoRA, adapters, prefix-tuning, and prompt-tuning for ESM2 -> GO.
- `04_quant_pruning.md` -- post-training vs. quantization-aware quantization, and structured vs. unstructured pruning.
- `05_architecture_novelty.md` -- feature selection, structure-function relationships, signal peptides, contact maps, and clustering diagnostics, each checked against what the prior repos already ran to failure.
