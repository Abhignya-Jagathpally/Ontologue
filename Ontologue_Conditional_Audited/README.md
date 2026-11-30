# Ontologue — conditional functional evidence learning (re-audited)

Research implementation of the last proposed conditional-information algorithm,
not a certified SOTA release. The frozen contemporary DGPRO-max model is the
immutable competitive anchor. The previous bounded transfer operator lives in
`evolution/` and is retained for comparison; the new root executes a different
model in `conditional/`. Original GitHub master, goal.md, bib.txt and website are
not modified. `research/original_request.txt` preserves the supplied brief;
`research/REQUIREMENTS.tsv` is an implementation/evidence audit, not a substitute
for working code.

## Actual active implementation

1. Load the exact historical contemporary lock, checkpoints and cached global
   embeddings. Verify 16 historical source files and the anchor policy.
2. Split the previously opened development cohort by cluster into fit, calibration
   and screen. The anchor was trained on a disjoint training partition, not on
   these query proteins. No audit or BioReason-Pro truth is loaded by training.
3. Reproduce sharp retrieval with native DIAMOND BTOP traceback and compare to
   original four-field HiGO-R2 scoring. Compute native DGPRO and raw ESM2 KNN.
4. Materialize actual ESM2-650M residue representations with exact revision,
   and BioMedBERT GO definitions with parent context. The biomedical text encoder
   is inspired by ProtST's use of biomedical text encoders; it is NOT a native
   ProtST or ProtNote model or a pretrained protein-text aligned checkpoint.
5. Validate and integrate supplied exact-sequence PDB CA coordinates, sparse
   contacts, structural neighbor embeddings, residue chemistry and independent
   reference-only MSA conservation. Query curated sites are withheld from model
   inputs; term-linked positive sites may supervise a separate attention-mass arm.
6. Generate candidate proposals out of fold across grouped fitting rows; train a
   separate all-fit proposal model for calibration/screening and inference.
   Train full-vocabulary context scores and frozen proposals. Score every eligible
   GO term; local attention uses a bounded number of proposed terms for compute
   only. Finite anchor warm start, signed local logits, no hard neural floor, no
   zero-score restriction. Shared function-conditioned low-rank key-space
   adaptation, residue/structure/profile evidence, full observed-label BCE.
7. Matched controls: context, unconditioned attention, local-only, aligned full,
   shuffled positions, shuffled annotation sets and shuffled functional text.
   Text is permuted within namespace and annotation-frequency bins without
   changing other evidence. Average dense per-batch seed probabilities before
   applying export truncation.
   The site-supervision arm is optional and separately evaluated. Each uses the
   same rows and budget; context masks input channels (same allocated parameters,
   not identical effective capacity). Three seeds by default; pilot uses one.
8. Preserve locked anchor thresholds and include a separately named
   recalibrated anchor control. Fit other thresholds on calibration only; report native CAFA metrics, extended
   metrics, adjusted paired mean IA-F intervals and held-out observed log-score
   difference. Strict pointwise development gate rejects ties and degradation.
   Separate calibration-fitted cardinality/frontier decoder for the selected
   predictor, also exported during FASTA inference; not autoregressive GO-GPT.
   Report observed-label calibration, rare-term AUPR and identity/organism
   strata as descriptive diagnostics, not additional acceptance metrics.
9. Seal selected checkpoint or preserve anchor with its original thresholds;
   label-free FASTA inference and GO-to-existing-protein reverse retrieval.
10. Optional matched external evaluator accepts native scored predictions with
    artifact checks and registered eligibility. It does not execute those native
    external algorithms and never declares SOTA solely from supplied scores.

## Run

Use the environment and native PFA / PU-GO repositories from your successful
`contemporary-01` run. Do not duplicate its weights or fill the old quota.
Required native tools: diamond (BTOP tested in preflight), cafaeval. Real CUDA
and pinned model downloads are required for real execution. The container used
for development here has CPU PyTorch only and neither native executable.

```bash
cd Ontologue_Conditional_Audited
export ONTOLOGUE_REFERENCE_RUN='/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_research/runs/contemporary-01'
export ONTOLOGUE_WORK='/actual/approved/writable/project/storage/ontologue'
export ONTOLOGUE_TEXT_REVISION=$(python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext").sha)')
sha256sum -c verification/SHA256SUMS.txt
python main.py --mode test
```

The default research path requires real biological inputs. `--sequence-only`
explicitly narrows the scope. It does not silently claim structure/site data.
Before spending full-scale GPU time, use the small diagnostic pathway:

```bash
bash scripts/run.sh --mode check --pilot --sequence-only
bash scripts/run.sh --pilot --sequence-only
```

For the biological study, provide the actual manifest described below:

```bash
bash scripts/run.sh --mode check --biological-manifest /absolute/path/biology.jsonl
bash scripts/run.sh --pilot --biological-manifest /absolute/path/biology.jsonl
bash scripts/run.sh --biological-manifest /absolute/path/biology.jsonl
```

Required mode demands at least 20 records per structure, conservation, term-linked
active-site and binding-site channel on the fit partition (configurable, a
software readiness floor not a scientifically justified sample-size target).
The manifest must be acquired and curated separately. No dummy files. The run
fails if there is insufficient evidence. Full runs are not automatic resume;
verified residue/text caches can be reused with a fresh output directory.

```bash
bash scripts/bundle.sh "$ONTOLOGUE_WORK/conditional-01"
python main.py --mode predict --run "$ONTOLOGUE_WORK/conditional-01" \
  --fasta /path/new.fasta --out "$ONTOLOGUE_WORK/prediction-01" \
  --biological-manifest /path/query-biology.jsonl --reverse-go GO:0003824
```

For a sequence-only checkpoint omit `--biological-manifest`. Prediction receives
no ground truth. The development selection may reject the full model; in that
case inference returns the original anchor. Full and site-supervised full are
predeclared candidate arms; either can win only by strict dominance of the
other and all controls. The mean endpoint bootstrap adjusts for both candidate
comparison families. `--mode benchmark --registry ...
--out ...` evaluates previously generated native prediction TSVs against a
registered cohort. See `research/INPUTS.md` for the format.

## Scientific boundaries

This implementation does not certify a new scientific contribution. Real full
pipeline execution, independent site attribution, native comparator execution,
complete current biological archive retrieval and source-level adjudication of
58,155 empty mapped records, fully cross-fitted scale-up, temporal acquisition
training, native ProtST/ProtNote alignment, autoregressive instruction fine-tuning,
de novo generation, all adaptation/alignment/compression cases and exhaustive
bibliography review remain outstanding. GOAlpha infrastructure restrictions
remain unresolved. The original strict all-applicable-metrics goal is not met.
Do not compare historical IA scores against published CAFA6 scores without
protocol parity. Existing audit and BioReason-Pro2 cohorts are diagnostic only.

Local fixtures exercise actual model gradients and checkpoint roundtrips, not
biological efficacy. Unknown annotations are not proven biological negatives.
No synthetic proteins enter the real training path. The new core is an explicit
research hypothesis, and must beat the actual DGPRO-max anchor and native SOTA
under independent matched evaluation before being described as a final result.

## Re-audit additions

See `research/REVIEW.md` and the updated compliance registry. The following
commands do not need GPU model training:

```bash
# Recover byte-exact original brief files from the pinned local Git commit.
bash scripts/verify_originals.sh /path/to/existing/Ontologue /path/to/verified-originals
# Reconstruct available frozen historical result tables.
python main.py --mode report --out /path/to/frozen-tables
# Add a completed new development run, verifying its report lock.
python main.py --mode report --run "$ONTOLOGUE_WORK/conditional-01" --out /path/to/new-tables
```

A separate archive-driven cohort builder addresses the recovered fresh
experimental GOA benchmark requirement. Supply genuine dated GAF/FASTA
snapshots, pinned alias and organism sources, an eligible reference FASTA
and exclusion FASTAs for all previous partitions/benchmarks.

```bash
python main.py --mode temporal --registry /path/to/temporal_sources.json --out /path/to/fresh-temporal
```

This performs actual overlap filtering, experimental annotation gain extraction,
DIAMOND identity stratification and MMseqs2 query clustering when run with those
inputs. This code does not train the historical forecast model or establish
comparator eligibility, and the actual archive and native binary stages were
not run here. The report command rebuilds available frozen tables, not missing
historical raw predictions or results. Do not run the full GPU study merely
because software tests pass.
