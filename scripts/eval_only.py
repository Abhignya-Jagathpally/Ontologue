#!/usr/bin/env python3
"""Re-run ONLY Stage 8 (evaluate) against an already-trained checkpoint,
without repeating Stage 6 (train, ~15h for full_lora) or Stage 7 (alignment).

Why this exists: pipeline/data_preprocessing.py had two real bugs (fixed in
this same change) that corrupted every test/val row's identity-bin label and
best-hit-train-id mapping, which in turn made pipeline/retrieval_baselines.py's
diamond_transfer_baseline report "no hit" for 100% of rows and
pipeline/blend.py's hard_identity_bin_blend never run. Neither bug touches
training at all (train/val/test row MEMBERSHIP is unchanged -- see the fix
commit), so the already-trained mean_pool_baseline.pt/sparse_term_local_head.pt
checkpoints are still valid; only the split's identity-bin/best-hit metadata
needed recomputing, plus actually scoring STLE without OOMing (the third fix
here, in pipeline/evaluate.py).

HONEST CAVEAT this script cannot paper over (see pipeline/inference.py's own
documented gaps #1/#2): this pipeline never persists the LoRA adapter deltas
or the SFT/RAFT-aligned ForwardHead weights to disk -- only
mean_pool_baseline.pt and sparse_term_local_head.pt are saved. So the encoder
rebuilt here is a FRESH LoRA scaffold (peft default: lora_B initialized to
zero, i.e. a no-op on top of the frozen base) feeding the loaded STLE head,
NOT the actually-trained end-to-end encoder+STLE combination the original
run produced. diamond_transfer is completely unaffected (pure retrieval, no
model). stle/novel_stack_blend numbers from this script are a real,
honestly-labeled lower bound on what STLE can do once genuinely retrained --
not a reproduction of the original training run's exact STLE behavior.

Usage:
  source scripts/env.sh
  python scripts/eval_only.py --scenario full_lora --checkpoint /mnt/storage/.../runs/phase1_full_lora \
      --out-dir /mnt/storage/.../runs/phase1_full_lora_eval_fix
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import load_config, log  # noqa: E402
from pipeline.model import MeanPoolBaseline, SparseTermLocalHead, TaxonEmbedding  # noqa: E402

MEAN_POOL_CKPT_NAME = "mean_pool_baseline.pt"
STLE_CKPT_NAME = "sparse_term_local_head.pt"
CLASS_WEIGHTS_NAME = "class_weights.npz"


def load_term_vocab(checkpoint_dir: Path) -> list:
    with np.load(checkpoint_dir / CLASS_WEIGHTS_NAME, allow_pickle=True) as npz:
        return [str(t) for t in npz["term_vocab"].tolist()]


def load_mean_pool_baseline(checkpoint_dir: Path, device) -> MeanPoolBaseline:
    """Rebuild MeanPoolBaseline (+ its wired TaxonEmbedding submodule) with
    shapes inferred from the saved state dict, exactly like
    pipeline/inference.py's load_mean_pool_head -- never trusted from cfg,
    since build_model's own placeholder vocab_size/taxon n_taxa=1 would
    otherwise mismatch the real trained checkpoint."""
    path = checkpoint_dir / MEAN_POOL_CKPT_NAME
    state_dict = torch.load(path, map_location=device)
    vocab_size, hidden_plus_taxon = state_dict["linear.weight"].shape
    taxon_embedding = None
    if "taxon_embedding.embedding.weight" in state_dict:
        n_taxa, taxon_dim = state_dict["taxon_embedding.embedding.weight"].shape
        taxon_embedding = TaxonEmbedding(n_taxa=int(n_taxa), embed_dim=int(taxon_dim)).to(device)
        hidden_dim = int(hidden_plus_taxon) - int(taxon_dim)
    else:
        hidden_dim = int(hidden_plus_taxon)
    head = MeanPoolBaseline(hidden_dim=hidden_dim, vocab_size=int(vocab_size), taxon_embedding=taxon_embedding)
    head.load_state_dict(state_dict)
    head.to(device)
    head.eval()
    print(f"[eval_only] mean_pool_baseline loaded: hidden_dim={hidden_dim}, vocab_size={vocab_size}")
    return head


def load_stle_head(checkpoint_dir: Path, device) -> SparseTermLocalHead:
    """Rebuild SparseTermLocalHead with shapes inferred from the saved state
    dict (build_model's own placeholder n_terms would otherwise mismatch)."""
    path = checkpoint_dir / STLE_CKPT_NAME
    state_dict = torch.load(path, map_location=device)
    n_terms, key_dim = state_dict["term_query.weight"].shape
    key_dim2, hidden_dim = state_dict["proj.weight"].shape
    assert key_dim == key_dim2, f"inconsistent key_dim: term_query={key_dim} proj={key_dim2}"
    kernel_sizes = tuple(sorted(
        state_dict[k].shape[-1] for k in state_dict if k.startswith("key_convs.") and k.endswith(".weight")
    ))
    head = SparseTermLocalHead(
        hidden_dim=int(hidden_dim), n_terms=int(n_terms), key_dim=int(key_dim),
        conv_kernel_sizes=kernel_sizes,
    ).to(device)
    head.load_state_dict(state_dict)
    head.eval()
    print(f"[eval_only] sparse_term_local_head loaded: hidden_dim={hidden_dim}, n_terms={n_terms}, key_dim={key_dim}")
    return head


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "phase1.yaml"))
    parser.add_argument("--scenario", type=str, default="full_lora")
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="existing run's output_dir -- must contain mean_pool_baseline.pt, "
                              "sparse_term_local_head.pt, class_weights.npz")
    parser.add_argument("--out-dir", type=str, required=True,
                         help="NEW directory for this eval-only run's eval_metrics.json etc. "
                              "(never reuses --checkpoint's dir, to avoid overwriting the original run's artifacts)")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args(argv)

    cfg = load_config(args.config, scenario=args.scenario, overrides=args.override)
    checkpoint_dir = Path(args.checkpoint)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in (MEAN_POOL_CKPT_NAME, STLE_CKPT_NAME, CLASS_WEIGHTS_NAME):
        if not (checkpoint_dir / name).is_file():
            print(f"[eval_only] ERROR: --checkpoint {checkpoint_dir} is missing {name}")
            return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval_only] device={device}")
    print(
        "[eval_only] HONEST CAVEAT: the LoRA adapter trained during the original run was never "
        "persisted to disk (pipeline/inference.py documents this same gap) -- the encoder rebuilt "
        "below is a FRESH LoRA scaffold (zero-init, == frozen base at this point), not the "
        "end-to-end-trained encoder STLE actually saw during its own training. stle/"
        "novel_stack_blend numbers from this script are a real but likely-understated lower bound, "
        "not a reproduction of the original training run. diamond_transfer is unaffected (no model)."
    )

    log("eval_only", "Stage 3: load + preprocess data (now with both id-mapping and pident-unit fixes)")
    from pipeline.data_loading import load_datasets
    from pipeline.data_preprocessing import clean_and_split

    raw = load_datasets(cfg)
    splits = clean_and_split(raw, cfg)

    log("eval_only", "Stage 4: build encoder + extract/select features")
    from pipeline.esm_encoder import build_encoder
    from pipeline.feature_extraction import extract_features
    from pipeline.feature_selection import select_features

    encoder = build_encoder(cfg, device)
    features = extract_features(encoder, splits, cfg)
    features = select_features(features, cfg)

    log("eval_only", "Stage 5 (partial): load trained mean_pool_baseline/sparse_term_local_head checkpoints")
    term_vocab = load_term_vocab(checkpoint_dir)
    mean_pool_baseline = load_mean_pool_baseline(checkpoint_dir, device)
    sparse_term_local_head = load_stle_head(checkpoint_dir, device)

    if mean_pool_baseline.vocab_size != len(term_vocab):
        print(
            f"[eval_only] ERROR: mean_pool_baseline.pt vocab_size={mean_pool_baseline.vocab_size} != "
            f"class_weights.npz term_vocab length={len(term_vocab)} -- checkpoint dir mixes artifacts "
            "from two different runs. Refusing to score with a misaligned vocabulary."
        )
        return 1

    model = {
        "mean_pool_baseline": mean_pool_baseline,
        "sparse_term_local_head": sparse_term_local_head,
        "encoder": encoder,
        "term_vocab": term_vocab,
        # triv3_baseline/forward_head/reverse_retriever deliberately omitted:
        # triv3 needs its own .fit() call this script does not repeat (not
        # needed for the diamond/stle/blend numbers this script targets);
        # forward_head's SFT/RAFT-aligned weights were never persisted
        # either (see the caveat printed above) -- scoring it here would
        # silently be an untrained flan-t5-small, worse than an honest skip.
    }

    log("eval_only", "Stage 8: evaluate (diamond_transfer / stle / novel_stack_blend; mean_pool scored too, forward_head/triv3 honestly skipped)")
    from pipeline.evaluate import run_evaluation

    metrics = run_evaluation(model, features, cfg, out_dir, splits=splits, device=device)
    print(f"\n[eval_only] Done. Metrics written under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
