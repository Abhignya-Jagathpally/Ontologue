"""Phase I local inference entrypoint -- not a server. Phase II's hosted
website is out of scope until requested.

Deliberately small: a standalone CLI that loads whatever
pipeline/train.py + pipeline/data_balance.py actually wrote under a
--checkpoint (== cfg["train"]["output_dir"]) directory, runs one or more
amino-acid sequences through the frozen/LoRA ESM2 encoder + the trained
MeanPoolBaseline head, and prints the top-K predicted GO terms.

Real on-disk artifacts this script depends on (verified against the actual
code, not assumed):

  - <checkpoint>/mean_pool_baseline.pt
        torch.save(mean_pool_baseline.state_dict(), ckpt_path) in
        pipeline/train.py's run_training (see train.py ~line 226-228).
        A plain nn.Linear state dict: keys "linear.weight" (vocab_size,
        hidden_dim) and "linear.bias" (vocab_size,). This script infers
        hidden_dim/vocab_size directly from "linear.weight".shape rather
        than trusting any config value, since pipeline/train.py itself
        documents (train.py ~line 183-195) that features["hidden_dim"] can
        be stale.

  - <checkpoint>/class_weights.npz
        np.savez(..., term_vocab=np.array(term_vocab, dtype=object)) in
        pipeline/data_balance.py's report_balance (~line 67-73), written to
        the SAME cfg["train"]["output_dir"] as the checkpoint above, during
        an earlier stage of the same main.py run. pipeline/train.py itself
        never writes the term vocabulary (its own train_result.json only
        stores "term_vocab_size", an int -- see train.py ~line 242/252) --
        class_weights.npz's "term_vocab" array is the ONLY GO-id-string
        vocabulary pipeline/*.py persists to disk anywhere. data_balance.py
        documents in its own comment (data_balance.py ~line 56-58) that this
        vocabulary's order ("sorted(term_counts.keys())" over train rows) is
        meant to match pipeline/train.py's _build_term_vocab (sorted
        distinct GO ids over features["train"]["go_ids"]) -- this script
        trusts that documented invariant but ALSO cross-checks vocab length
        against mean_pool_baseline.pt's actual output width and refuses to
        run (clear error, not silently wrong predictions) if they disagree.

KNOWN, HONEST GAPS this script cannot paper over (found by reading
pipeline/train.py, pipeline/esm_encoder.py, pipeline/feature_selection.py,
and pipeline/config.py fully before writing this file):

  1. No resolved-config snapshot is ever written under output_dir by this
     pipeline (no yaml.dump/json.dump of cfg, no shutil.copy of the YAML,
     anywhere in pipeline/*.py or main.py). So this script cannot "read
     back" which ESM2 checkpoint / LoRA settings produced a given run --
     it takes a --config pointing at the same YAML config.yaml that was
     passed to main.py for that run (same role main.py's own --config
     plays), and loudly warns that correctness depends on that matching.

  2. No LoRA adapter weights are ever saved by this pipeline. pipeline/
     esm_encoder.py's EsmEncoder._apply_lora() wraps the backbone with a
     fresh peft LoraConfig/get_peft_model() at build time, but nothing in
     pipeline/train.py (or anywhere else) ever calls .save_pretrained() on
     that adapter, and run_training() never backprops into the encoder at
     all (only mean_pool_baseline/triv3_baseline/reverse_retriever are
     fit). So if cfg["encoder"]["peft"] is set, this script rebuilds the
     SAME architecture (frozen base + a freshly-initialized LoRA adapter)
     the training run used, and prints a clear warning that this adapter
     is untrained scaffolding, not a restored fine-tuned adapter.

  3. pipeline/feature_selection.py fits a static PCA on train embeddings
     in memory and reduces every split's embedding width before
     mean_pool_baseline.pt is ever trained on it (see feature_selection.py
     select_features(), and train.py's own hidden_dim note at ~line
     183-195) -- but the fitted PCA's components/mean are NEVER persisted
     to disk anywhere. If mean_pool_baseline.pt's hidden_dim (from
     "linear.weight".shape) does not match the raw encoder's hidden_dim,
     this checkpoint was trained on PCA-reduced embeddings whose exact
     transform cannot be reconstructed from anything on disk. Rather than
     silently feeding wrong-width or fabricated-projection embeddings into
     the trained head, this script detects that mismatch and exits with a
     clear error instead of a raw shape-mismatch traceback or (worse) a
     fabricated PCA.

Usage:
  python pipeline/inference.py --checkpoint <output_dir> --sequence MKT...
  python pipeline/inference.py --checkpoint <output_dir> --fasta proteins.fasta --top-k 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR.parent
# Running `python pipeline/inference.py` directly makes Python auto-insert
# this script's OWN directory (.../pipeline) as sys.path[0] -- which shadows
# the real third-party `peft` package with this repo's pipeline/peft.py
# (decoder-side PEFT wrappers), causing a circular import the moment
# pipeline/peft.py itself does `from peft import ...`. Drop that
# auto-inserted entry and put the repo ROOT on sys.path instead (same thing
# main.py does, since main.py lives at ROOT, not inside pipeline/).
if sys.path and Path(sys.path[0]).resolve() == _SCRIPT_DIR:
    sys.path.pop(0)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import load_config, log  # noqa: E402
from pipeline.model import MeanPoolBaseline  # noqa: E402

MEAN_POOL_CKPT_NAME = "mean_pool_baseline.pt"
CLASS_WEIGHTS_NAME = "class_weights.npz"
DEFAULT_TOP_K = 10


def check_checkpoint_dir(checkpoint_dir: Path) -> None:
    """Verify the two real on-disk artifacts this script depends on are
    present under checkpoint_dir. Exits(1) with a clear, specific message
    (never a raw traceback) if anything expected is missing."""
    expected = {
        "mean_pool_baseline.pt (trained MeanPoolBaseline state dict, written by "
        "pipeline/train.py's run_training)": checkpoint_dir / MEAN_POOL_CKPT_NAME,
        "class_weights.npz (GO term vocabulary, written by pipeline/data_balance.py's "
        "report_balance to the SAME output_dir)": checkpoint_dir / CLASS_WEIGHTS_NAME,
    }
    missing = [(desc, path) for desc, path in expected.items() if not path.is_file()]
    if not checkpoint_dir.is_dir():
        print(f"[inference] ERROR: --checkpoint directory does not exist: {checkpoint_dir}")
        print("[inference] Expected this directory to be a cfg['train']['output_dir'] from a completed training run.")
        sys.exit(1)
    if missing:
        print(f"[inference] ERROR: --checkpoint directory {checkpoint_dir} is missing expected file(s):")
        for desc, path in missing:
            print(f"[inference]   - {path}  <- {desc}")
        print(
            "[inference] This checkpoint directory does not look like a completed Ontologue "
            "Phase I run (expects both main.py Stage 3's class_weights.npz and Stage 6's "
            "mean_pool_baseline.pt to have written to the same output_dir)."
        )
        sys.exit(1)
    print(f"[inference] checkpoint dir OK: {checkpoint_dir} (found {', '.join(p.name for _, p in expected.items())})")


def load_term_vocab(checkpoint_dir: Path) -> List[str]:
    """Load the GO term vocabulary from class_weights.npz (written by
    pipeline/data_balance.py -- see module docstring for why this is the
    only persisted vocabulary file)."""
    path = checkpoint_dir / CLASS_WEIGHTS_NAME
    log("inference", f"loading term_vocab from {path}")
    with np.load(path, allow_pickle=True) as npz:
        term_vocab = [str(t) for t in npz["term_vocab"].tolist()]
    print(f"[inference] loaded term_vocab: size={len(term_vocab)}")
    return term_vocab


def load_mean_pool_head(checkpoint_dir: Path, device: torch.device) -> Tuple[MeanPoolBaseline, int, int]:
    """Load mean_pool_baseline.pt and rebuild MeanPoolBaseline with
    hidden_dim/vocab_size inferred from the saved state dict's
    "linear.weight" shape (vocab_size, hidden_dim) -- not trusted from any
    config value, matching pipeline/train.py's own documented caution about
    stale hidden_dim values."""
    path = checkpoint_dir / MEAN_POOL_CKPT_NAME
    log("inference", f"loading mean_pool_baseline state dict from {path}")
    state_dict = torch.load(path, map_location=device)
    weight = state_dict.get("linear.weight")
    if weight is None:
        print(
            f"[inference] ERROR: {path} does not contain the expected 'linear.weight' key "
            f"(found keys: {list(state_dict.keys())}) -- this is not the MeanPoolBaseline "
            f"state dict pipeline/train.py's run_training writes."
        )
        sys.exit(1)
    vocab_size, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    head = MeanPoolBaseline(hidden_dim=hidden_dim, vocab_size=vocab_size)
    head.load_state_dict(state_dict)
    head.to(device)
    head.eval()
    print(f"[inference] mean_pool_baseline loaded: hidden_dim={hidden_dim}, vocab_size={vocab_size}")
    return head, hidden_dim, vocab_size


def load_encoder(config_path: str, device: torch.device):
    """Rebuild the ESM2 encoder exactly as pipeline/esm_encoder.py's
    build_encoder does at training time, from --config. See module
    docstring gap #1/#2: no resolved-config snapshot or trained LoRA
    adapter is ever persisted by this pipeline, so this is a best-effort
    reconstruction from the SAME YAML config that was passed to main.py for
    the run that produced --checkpoint, not a restore of a saved state."""
    from pipeline.esm_encoder import build_encoder

    print(
        f"[inference] loading encoder config from --config={config_path} -- NOTE: this "
        f"pipeline never writes a resolved-config snapshot under --checkpoint, so this MUST "
        f"be the same config file used for the training run that produced that checkpoint, "
        f"or results will be meaningless."
    )
    cfg = load_config(config_path)
    peft_cfg = cfg.get("encoder", {}).get("peft")
    if peft_cfg:
        print(
            "[inference] WARNING: cfg['encoder']['peft'] is set, but pipeline/train.py never "
            "trains the encoder (only mean_pool_baseline/triv3_baseline/reverse_retriever are "
            "fit) and never saves a LoRA adapter checkpoint. The LoRA adapter built here is "
            "freshly-initialized scaffolding (peft default: lora_B starts at zero, so at init "
            "it is a no-op on top of the frozen base), NOT a restored fine-tuned adapter."
        )
    encoder = build_encoder(cfg, device)
    return encoder, cfg


def read_fasta_sequences(path: str) -> List[Tuple[str, str]]:
    """Read (record_id, sequence) pairs from a FASTA file via Bio.SeqIO
    (biopython is a declared dependency -- see requirements.txt)."""
    try:
        from Bio import SeqIO
    except ImportError:
        print(
            "[inference] ERROR: --fasta requires biopython (Bio.SeqIO), which is listed in "
            "requirements.txt but is not importable in this environment. Install it or use "
            "--sequence instead."
        )
        sys.exit(1)
    fasta_path = Path(path)
    if not fasta_path.is_file():
        print(f"[inference] ERROR: --fasta file not found: {fasta_path}")
        sys.exit(1)
    records = [(record.id, str(record.seq)) for record in SeqIO.parse(str(fasta_path), "fasta")]
    if not records:
        print(f"[inference] ERROR: no sequences parsed from --fasta file: {fasta_path}")
        sys.exit(1)
    print(f"[inference] loaded {len(records)} sequence(s) from {fasta_path}")
    return records


def _check_hidden_dim_match(encoder_hidden_dim: int, checkpoint_hidden_dim: int) -> None:
    """Refuse to run rather than silently feed the wrong-width embedding
    into the trained head -- see module docstring gap #3 (unpersisted
    static PCA in pipeline/feature_selection.py)."""
    if encoder_hidden_dim == checkpoint_hidden_dim:
        return
    print(
        f"[inference] ERROR: raw encoder hidden_dim={encoder_hidden_dim} does not match "
        f"mean_pool_baseline.pt's trained hidden_dim={checkpoint_hidden_dim}. This checkpoint "
        f"was very likely trained on PCA-reduced embeddings (pipeline/feature_selection.py's "
        f"static PCA, fit in-memory during that training run and never persisted to disk -- "
        f"see this file's module docstring, gap #3). There is no saved PCA transform to "
        f"reproduce that reduced embedding space, so standalone inference cannot honestly "
        f"reconstruct the exact training-time input. Refusing to run rather than silently "
        f"produce meaningless predictions."
    )
    sys.exit(1)


def run_inference(encoder, head: MeanPoolBaseline, sequences: List[str]) -> np.ndarray:
    """Encoder mean-pool -> MeanPoolBaseline -> sigmoid. Returns (n, vocab_size) float array."""
    pooled = encoder.mean_pool(sequences)  # (n, hidden_dim)
    _check_hidden_dim_match(int(pooled.shape[-1]), head.hidden_dim)
    with torch.no_grad():
        logits = head(pooled.to(next(head.parameters()).device))  # (n, vocab_size)
        scores = torch.sigmoid(logits).detach().cpu().numpy()
    return scores


def format_topk_table(term_vocab: List[str], scores_row: np.ndarray, top_k: int) -> str:
    """Simple two-column table: GO id, score, highest score first."""
    order = np.argsort(-scores_row)[:top_k]
    lines = [f"{term_vocab[i]:<14}{scores_row[i]:.4f}" for i in order]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Ontologue Phase I local inference entrypoint (not a server -- see module docstring)."
    )
    parser.add_argument("--checkpoint", required=True, help="training output_dir (cfg['train']['output_dir'])")
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "base.yaml"),
        help="YAML config used for the training run that produced --checkpoint (same role as main.py's --config)",
    )
    seq_group = parser.add_mutually_exclusive_group(required=True)
    seq_group.add_argument("--sequence", help="a single amino-acid sequence string")
    seq_group.add_argument("--fasta", help="path to a FASTA file of one or more sequences")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"top-K GO terms to print (default {DEFAULT_TOP_K})")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda")
    args = parser.parse_args(argv)

    checkpoint_dir = Path(args.checkpoint)
    check_checkpoint_dir(checkpoint_dir)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                           ("cpu" if args.device == "auto" else args.device))
    print(f"[inference] using device={device}")

    term_vocab = load_term_vocab(checkpoint_dir)
    head, hidden_dim, vocab_size = load_mean_pool_head(checkpoint_dir, device)
    if len(term_vocab) != vocab_size:
        print(
            f"[inference] ERROR: term_vocab length ({len(term_vocab)}, from {CLASS_WEIGHTS_NAME}) != "
            f"mean_pool_baseline.pt's output width ({vocab_size}). pipeline/data_balance.py's own "
            f"comment documents that these are supposed to match (both are sorted(distinct GO ids) "
            f"over the real training split) -- a mismatch means this checkpoint dir mixes artifacts "
            f"from two different runs, or one of the two stages was re-run independently. Refusing "
            f"to guess an alignment between scores and GO-id strings."
        )
        return 1

    encoder, cfg = load_encoder(args.config, device)

    if args.sequence:
        records = [("query", args.sequence)]
    else:
        records = read_fasta_sequences(args.fasta)

    sequences = [seq for _id, seq in records]
    scores = run_inference(encoder, head, sequences)

    for row_idx, (record_id, _seq) in enumerate(records):
        print(f"\n[inference] === top-{args.top_k} predicted GO terms: {record_id} ===")
        print(format_topk_table(term_vocab, scores[row_idx], args.top_k))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
