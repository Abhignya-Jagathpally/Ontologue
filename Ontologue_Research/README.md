# Ontologue — canonical research pipeline

One root `main.py`. This release closes the missing contemporary training-data track, rather than claiming the old frozen checkpoint is SOTA. It retains the previously validated historical predictor and its byte-identical competitive engine. It adds a separately trained contemporary track and a definition-conditioned classifier, which must beat matched controls before selection. **SOTA is not established.**

## Run on the existing workstation

Use the Python environment from the successful competitive run. You need `mmseqs`, `diamond`, `cafaeval`, PyTorch, transformers, datasets, huggingface_hub, scipy, numpy, pandas, scikit-learn and PyYAML; pinned native PFA and PU-GO repositories are read from the existing `competitive_local.yaml`. Do not reinstall or redownload the prior checkpoint. The package can be run standalone; the historical data/checkpoints and source repository remain unchanged.

```bash
export ONTOLOGUE_RUNTIME=/actual/path/to/ontologue_unified
export ONTOLOGUE_WORK=/actual/approved/project_or_scratch/ontologue
# The runtime must contain configs/competitive_local.yaml and runs/data-site-stage/manifest.json.
# The work directory must have sufficient user quota as well as filesystem space.
cd Ontologue_Research
bash scripts/run.sh --mode check
bash scripts/run.sh
```

The default full run trains new classifiers. It does not train a PLM from scratch, nor overwrite the old checkpoint. It reuses compatible, verified historical embeddings by exact sequence hash, not accession alone; all other embeddings are extracted using the existing pinned ESM2-650M feature implementation. The default is one seed, 12 epochs per method/aspect, full available eligible corpus, and 16 CPU threads inherited from the prior configuration. The single visible GPU is used as assigned by the scheduler. Native PU-GO network architecture (BCE objective) is the matched control. The semantic and shuffled-semantic heads share architecture and training budget. No test labels are used for selection.

For a fresh run choose a new output with `--out /approved/scratch/new-run`. `--resume` checks the exact configuration, source and completed artifact locks. It can reuse completed corpus, split, embedding and fitting stages. A partially created stage directory is deliberately not silently deleted or treated as completed; inspect the failed stage and preserve it before restarting with a new output or moving the incomplete stage aside. Do not edit a lock to bypass verification. Resume does not repair corrupt or half-written model outputs.

### CAFA scoring resources

The default inherits the previously validated historical ontology and IA weights. The BioReason-Pro 2 authors specify GO 2023-01-01 and CAFA6 IA weights for their published comparison. If you have an authorized copy of their exact ontology and CAFA6 IA file, set `data.ontology`, `ia`, and `ia_scope` in `configs/research.yaml` **before running**. The run records their hashes. IA is obtained by the user from the CAFA6 Kaggle competition under its terms; it is not bundled. No claim of evaluator parity is made merely because a file is named CAFA6. The default is a common historical-IA diagnostic, not a published-score reproduction. 

### Outputs

```
contemporary-01/
  run_lock.json
  status.json
  corpus/{quality,manifest}.json
  prepared/{quality,manifest}.json
  features/esm650/                         # arrays and verified manifests
  fit/{history,model_lock}.json
  policy_lock.json
  selection/{calibration,screen,extended,paired}.json
  audit/{metrics,extended_metrics,paired,status,prediction_hashes}.json
  audit/official_means.tsv
  external/status.json
  external/full/{metrics,extended_metrics,prediction_hashes}.json
  external/full/official_means.tsv
  external/full/official_by_namespace.tsv
  external/full/official/evaluation_all.tsv
```

Upload compact results, not the large arrays and checkpoints. Use `bash scripts/bundle.sh "$ONTOLOGUE_WORK/contemporary-01"` to collect JSON, logs and official summary TSVs. On a failed stage the script still collects available diagnostic evidence.

## Design

1. Start with previously prepared historical GO-GPT development data (train and validation only). Stream `proteins/train` and `proteins_extra/train` from `wanglab/bioreason-pro-v2` at immutable revision `26c5b0c34a8a416b13f10dc8e2801192d2b9c941`. Merge tier 1 and tier 2 GO annotations, preserve source membership and historical residue-sidecar evidence, quarantine conflicting accessions and external accessions/exact sequences. Read only external IDs and sequences for exclusion before training. The new dataset is a contemporary expansion, not a historically eligible reconstruction or a byte-identical reproduction of GO-GPT's training set. Source counts, discarded terms and mapping statistics are printed. No synthetic data enter the real experiment.
2. Repartition from scratch with MMseqs2 (30% identity, 80% bidirectional coverage), keeping identical sequences together. Move implicated held-out groups into training and reverify all partition pairs. Require zero detected cross-partition hits, otherwise abort. This is a heuristic homology screen, not a proof of no evolutionary relatedness. New audit is held out from the new models but is not a prospective temporal cohort.
3. Compare native DGPRO-BCE, semantic head, shuffled-definition semantic head with identical training rows, encoder, optimizer and epoch budgets. GO text comes only from the ontology names, definitions and synonyms. TF-IDF/SVD and one parent averaging step are deterministic, fixed features. The term classifier weight is a shared semantic function plus a learned residual scaled by `sqrt(n/(n+50))`; rare terms receive more parameter sharing, common terms more independent capacity. This is a concrete hypothesis rather than established novelty. Score with BCE over observed labels, which still treats unknowns as negative in annotated aspects. Historical PU ranking remains a prior comparator, not a claim that PU is ineffective.
4. Generate full-reference sharp DIAMOND vote (the inherited HiGO-R2 transfer **component**, not the whole native HiGO-R2 stacker), raw ESM cosine retrieval, and fixed max controls. The shuffled-semantic arm can veto a candidate but is never a deployment model.
5. Split development validation by sequence group into threshold calibration and screen. Choose the semantic challenger by calibration only; accept only if it exceeds the strongest control by at least 0.005 mean fixed IA-F, its paired group-bootstrap lower 95% bound is positive and its macro AUPR is not worse. Otherwise keep the best deployable calibration control. Freeze the policy before opening the new audit or external truth. Report all selected relevant controls and paired audit differences.
6. Compare on the 6,112-protein public BioReason-Pro 2 diagnostic benchmark, union of both GO tiers, respecting scored aspects. Evaluate released GO-GPT ep75 binary predictions and any registered external TSV comparators using the same ontology and IA. Also report a GO-GPT-unseen subset when flags and aspect coverage permit. No tuning on this benchmark. Use common CAFA Fmax/IA-Fmax/Smin and extended observed-label AUPR/AUROC/MCC/Jaccard/accuracy. Fmax is an oracle-threshold descriptive measure; fixed-threshold metrics use development thresholds. The released GO-GPT term sets cannot provide a complete score ranking.

For other native comparators, register `comparators: {method: {path: /path/pred.tsv, sha256: ..., thresholds: {MF: 0.5, BP: 0.5, CC: 0.5}}}` before the run. Each TSV must contain query accession, GO ID, score, with no header. These are evaluation inputs, never training features. Native GOAlpha execution still needs approved container permissions and storage; the package does not fake its predictions or claim to run BioReason-Pro 2. The original benchmarks were already inspected, so even a better diagnostic score requires an untouched temporal confirmation cohort and verified information-access parity to support an external SOTA claim.

## Historical track

`bash scripts/run_final.sh` invokes the preserved prior locked-checkpoint path. It is not the contemporary training run. All previous evidence and negative findings are under `research/`; `research/CLOSEOUT.md` describes the historical consolidation, not the newly added training track. Original `goal.md`, `bib.txt` and `ectended_Data_Table.txt` are authoritative in your GitHub repository; the installer never changes them. The native competitive engine is byte-identical to the validated previous run.

Optional: install the package into the audited master checkout with `bash scripts/install_into_master.sh /path/to/Ontologue`. It refuses unexpected collisions and backs up the old root entrypoint. Review the diff on a new branch; no remote changes are made automatically.

## Verification and limitations

`OMP_NUM_THREADS=1 python -m unittest discover -s tests -v` runs local tests. The synthetic model optimization/checkpoint roundtrip, quarantine, closure, exact sequence grouping, cache verification and policy controls have passed. The environment here lacks datasets/transformers and native CLI tools/GPU, so full real contemporary training and external evaluation have **not** run. No claims of SOTA or complete alignment with the entire original brief. In particular: complete M-CSA/BioLiP2, structural contact/distance and conservation integration, independent residue-level attribution, instruction and reverse generation, all fine-tuning techniques, exhaustive bibliography/top-ten CAFA6 coverage, multi-seed replication and independent prospective competitive validation remain unfinished. No Phase II website work.
