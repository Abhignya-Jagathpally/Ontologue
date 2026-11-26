# `pipeline/inference.py` usage

`pipeline/inference.py` is a fully-implemented but currently undiscoverable
module: nothing else in the repo imports it or calls its `main()`, and
`main.py`'s pipeline stages never invoke it. It is a standalone, local
(non-server) CLI for Phase I: given a `--checkpoint` directory produced by a
completed `main.py` run (it expects both `mean_pool_baseline.pt`, written by
`pipeline/train.py`'s `run_training`, and `class_weights.npz`, written by
`pipeline/data_balance.py`'s `report_balance`, to be present in that same
directory) and the same `--config` YAML that drove that training run, it
rebuilds the ESM2 encoder and the trained `MeanPoolBaseline` head, mean-pools
one or more amino-acid sequences through them, and prints the top-K
predicted GO terms with their sigmoid scores. It refuses to run (clear error,
not a fabricated result) if the checkpoint directory is incomplete, if
`class_weights.npz`'s term vocabulary length disagrees with the trained
head's output width, or if the raw encoder's hidden_dim doesn't match the
head's trained hidden_dim (the unpersisted-PCA case documented in the file's
own module docstring).

## Exact CLI invocation

Single sequence:

```
venv/bin/python3 pipeline/inference.py --checkpoint <output_dir> --sequence MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWELVMGDGDRRFSTLKSTVEAIWAGIKATEAAVSEE
```

FASTA file of one or more sequences, with a custom top-K:

```
venv/bin/python3 pipeline/inference.py --checkpoint <output_dir> --fasta proteins.fasta --top-k 5
```

### Flags (from the script's own `argparse` setup, `pipeline/inference.py` `main()`)

- `--checkpoint` (required): the training `output_dir` (i.e.
  `cfg["train"]["output_dir"]`) of a completed run. Must contain both
  `mean_pool_baseline.pt` and `class_weights.npz`.
- `--config` (default `configs/base.yaml`, relative to repo root): the YAML
  config used for the training run that produced `--checkpoint` -- same role
  as `main.py`'s own `--config`. No resolved-config snapshot is ever written
  under `output_dir` by this pipeline, so this MUST be the same config file,
  or results are meaningless (see the module docstring's "known, honest
  gaps" #1 and #2 for why: no persisted LoRA adapter, no persisted PCA
  transform).
- `--sequence` (mutually exclusive with `--fasta`, one required): a single
  amino-acid sequence string.
- `--fasta` (mutually exclusive with `--sequence`, one required): path to a
  FASTA file of one or more sequences (requires `biopython`).
- `--top-k` (default `10`): number of top-scoring GO terms to print per
  sequence.
- `--device` (default `auto`): `auto|cpu|cuda`.

Note: it is intentionally a standalone post-training CLI, invoked directly
by a person after a training run completes, not a `main.py` pipeline stage.
