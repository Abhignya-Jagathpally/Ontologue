#!/usr/bin/env python3
"""Prompt-level RAG ablation for ForwardHead (seq->GO generation head).

Question: does adding retrieved homolog context ("a similar protein is
annotated with GO:X, GO:Y...") to ForwardHead's instruction prompt improve
its seq->GO predictions, measured against pipeline/blend.py's
non-learned diamond+STLE identity-bin blend?

Design (deliberately SFT-only, not SFT+RAFT):
  Arm A (no_rag): ForwardHead SFT'd exactly as pipeline/train.py's
      _sft_forward_head already does -- unchanged prompts.
  Arm B (rag):    Same SFT function, same data, same seed/epochs/lr, but
      every prompt additionally carries its best-hit homolog's GO terms
      (pipeline.instruction_formatting.format_seq_to_go_prompt's new
      retrieved_context parameter).

Both arms are SFT-only so the comparison isolates the prompt change --
comparing a RAG-SFT-only run against the original run's SFT+RAFT forward_head
score (0.5666 Fmax, see phase1_full_lora/eval_metrics.json) would confound
the prompt change with RAFT itself. RAFT-on-top-of-RAG is a legitimate
follow-up, not done here.

Retrieval mechanism (train rows): a dedicated train-vs-train self search
(mmseqs/diamond), excluding self-hits, independent of
pipeline/data_preprocessing.py's test/val-vs-train search -- SFT needs a
leave-one-out neighbor for every TRAIN row, which clean_and_split() does not
otherwise compute. Retrieval mechanism (test/val rows): the already-fixed
splits["best_hit_train_id"] / train_rows_by_id mapping (same one
pipeline/retrieval_baselines.py's diamond_transfer_baseline uses) -- the
exact bug fix this ablation builds on.

Usage:
  source scripts/env.sh
  python scripts/ablation_rag_forward_head.py --scenario full_lora \
      --out-dir /mnt/storage/.../runs/phase1_full_lora_rag_ablation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import load_config, log  # noqa: E402

MAX_CONTEXT_TERMS = 10


def _self_best_hit_excluding_self(rows: list, mmseqs_bin, diamond_bin, work_dir: Path) -> dict:
    """Train-vs-train leave-one-out best hit: search `rows` (each carrying
    "id") against itself, drop self-hits (query==target), keep the best
    remaining per query. Returns {row_id: best_hit_row_id_or_None}.

    Reuses pipeline/data_preprocessing.py's _write_fasta -- same FASTA
    convention (">id\\nsequence") every other search in this pipeline uses,
    not re-derived."""
    import subprocess
    from pipeline.data_preprocessing import _write_fasta

    work_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = work_dir / "train_self.fasta"
    _write_fasta(fasta_path, rows, id_key="id")

    best: dict = {}
    if mmseqs_bin:
        tmp_dir = work_dir / "self_search_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        result_tsv = work_dir / "train_self_search.tsv"
        subprocess.run(
            [mmseqs_bin, "easy-search", str(fasta_path), str(fasta_path), str(result_tsv), str(tmp_dir),
             "--format-output", "query,target,pident", "-v", "1"],
            check=True,
        )
        with open(result_tsv) as f:
            for line in f:
                query, target, pident = line.strip().split("\t")
                if query == target:
                    continue
                pident_pct = float(pident)  # mmseqs easy-search pident is already 0-100, see pipeline/data_preprocessing.py's fix
                if query not in best or pident_pct > best[query][1]:
                    best[query] = (target, pident_pct)
    else:
        db_path = work_dir / "train_self_db"
        out_tsv = work_dir / "train_self_search.tsv"
        subprocess.run([diamond_bin, "makedb", "--in", str(fasta_path), "-d", str(db_path)], check=True)
        subprocess.run(
            [diamond_bin, "blastp", "-q", str(fasta_path), "-d", str(db_path), "-o", str(out_tsv),
             "--outfmt", "6", "qseqid", "sseqid", "pident"],
            check=True,
        )
        with open(out_tsv) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                query, target, pident = parts[0], parts[1], float(parts[2])
                if query == target:
                    continue
                if query not in best or pident > best[query][1]:
                    best[query] = (target, pident)

    print(f"[ablation_rag] train-vs-train self search: {len(best)}/{len(rows)} rows found a (non-self) hit")
    return {q: v[0] for q, v in best.items()}


def _build_context_list(row_ids: list, best_hit: dict, rows_by_id: dict) -> list:
    """One list[str] (or None) of a neighbor's GO ids per row_id, capped at
    MAX_CONTEXT_TERMS so prompts stay bounded (same max_length concern
    pipeline/train.py's _sft_forward_head docstring already documents)."""
    out = []
    n_hit = 0
    for rid in row_ids:
        hit_id = best_hit.get(rid)
        hit_row = rows_by_id.get(hit_id) if hit_id is not None else None
        if hit_row is None:
            out.append(None)
            continue
        n_hit += 1
        out.append(sorted(set(hit_row.get("go_ids") or []))[:MAX_CONTEXT_TERMS])
    print(f"[ablation_rag] retrieved_context built: {n_hit}/{len(row_ids)} rows have a homolog hint")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "phase1.yaml"))
    parser.add_argument("--scenario", type=str, default="full_lora")
    parser.add_argument("--baseline-checkpoint", type=str,
                         default=str(ROOT.parent / "ontologue_phase1" / "runs" / "phase1_full_lora"),
                         help="existing run dir -- only used to borrow class_weights.npz's term_vocab "
                              "for consistent metric scoring, same vocabulary as every other arm")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args(argv)

    import numpy as np
    from pipeline.data_loading import load_datasets
    from pipeline.data_preprocessing import clean_and_split
    from pipeline.esm_encoder import build_encoder
    from pipeline.feature_extraction import extract_features
    from pipeline.feature_selection import select_features
    from pipeline.go_vocabulary import load_go_graph
    from pipeline.model import ForwardHead
    from pipeline.train import _sft_forward_head
    from pipeline.evaluate import run_evaluation

    cfg = load_config(args.config, scenario=args.scenario, overrides=args.override)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ablation_rag] device={device}")

    baseline_dir = Path(args.baseline_checkpoint)
    with np.load(baseline_dir / "class_weights.npz", allow_pickle=True) as npz:
        term_vocab = [str(t) for t in npz["term_vocab"].tolist()]
    print(f"[ablation_rag] borrowed term_vocab (size={len(term_vocab)}) from {baseline_dir}/class_weights.npz")

    log("ablation_rag", "Stage 3: load + preprocess data")
    raw = load_datasets(cfg)
    splits = clean_and_split(raw, cfg)

    log("ablation_rag", "Stage 4: build encoder + extract features (sequences only needed, not the embeddings)")
    encoder = build_encoder(cfg, device)
    features = extract_features(encoder, splits, cfg)
    features = select_features(features, cfg)

    go_graph = load_go_graph(cfg)

    import shutil
    mmseqs_bin = shutil.which("mmseqs")
    diamond_bin = shutil.which("diamond")
    data_dir = Path(cfg["data"]["data_dir"])
    train_rows_by_id = {row["id"]: row for row in splits["train"]}

    log("ablation_rag", "computing train-vs-train leave-one-out retrieval context for SFT")
    train_self_best_hit = _self_best_hit_excluding_self(
        splits["train"], mmseqs_bin, diamond_bin, data_dir / "homology_split_work" / "rag_ablation_train_self"
    )
    train_context = _build_context_list(features["train"]["protein_ids"], train_self_best_hit, train_rows_by_id)

    log("ablation_rag", "computing test/val retrieval context from the (now-fixed) best_hit_train_id mapping")
    test_context = _build_context_list(
        features["test"]["protein_ids"], splits["best_hit_train_id"]["test"], train_rows_by_id
    )
    val_context = _build_context_list(
        features["val"]["protein_ids"], splits["best_hit_train_id"]["val"], train_rows_by_id
    )

    decoder_checkpoint = cfg.get("model", {}).get("decoder_checkpoint", "google/flan-t5-small")
    sequences = features["train"]["sequences"]
    go_ids_list = features["train"]["go_ids"]

    results = {}
    for arm_name, context_list in (("no_rag", None), ("rag", train_context)):
        log("ablation_rag", f"=== Arm '{arm_name}': SFT ForwardHead ({'no retrieved context' if context_list is None else 'with retrieved context'}) ===")
        forward_head = ForwardHead(decoder_checkpoint, cfg, device, go_graph=go_graph)
        sft_result = _sft_forward_head(forward_head, sequences, go_ids_list, cfg, device, retrieved_context_list=context_list)
        print(f"[ablation_rag] Arm '{arm_name}' SFT result: {sft_result}")

        arm_out_dir = out_dir / arm_name
        arm_out_dir.mkdir(parents=True, exist_ok=True)
        model = {"forward_head": forward_head, "term_vocab": term_vocab}
        # Thread this arm's retrieved context into evaluate.py's forward_head
        # scorer via the same features dict ForwardHead's own eval path
        # reads from -- _score_forward_head builds known_go_terms from
        # split only today; simplest safe approach here is to monkeypatch
        # generate_go_terms with context baked in via a thin wrapper, so
        # run_evaluation's own, already-tested scoring path needs no changes.
        if context_list is not None:
            # run_evaluation's own loop order is `for split_name in ("test", "val")`
            # (pipeline/evaluate.py) -- bind ONE wrapper over the concatenation in
            # that exact order, not two separate binds (a second bind would
            # silently clobber the first before run_evaluation ever calls either).
            _bind_retrieved_context(forward_head, test_context + val_context)

        metrics = run_evaluation(
            model, features, cfg, arm_out_dir, splits=splits, device=device,
        )
        results[arm_name] = metrics

    print("\n[ablation_rag] === SUMMARY: forward_head, no_rag vs rag, vs novel_stack_blend (see the eval-only rerun) ===")
    for arm_name in ("no_rag", "rag"):
        for split_name in ("test", "val"):
            row = results[arm_name].get(split_name, {}).get("forward_head", {})
            print(f"[ablation_rag] {arm_name} / {split_name}: "
                  f"fmax={row.get('fmax')} smin={row.get('smin')} aupr={row.get('aupr')} "
                  f"auc={row.get('auc')} mcc={row.get('mcc')}")

    import json
    with open(out_dir / "rag_ablation_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[ablation_rag] Done. Full metrics under {out_dir}")
    return 0


def _bind_retrieved_context(forward_head, combined_context_list: list) -> None:
    """Wrap forward_head.generate_go_terms ONCE so pipeline/evaluate.py's
    unmodified _score_forward_head (which only ever passes
    known_go_terms_list, never retrieved_context_list) still gets this arm's
    retrieved context threaded into every prompt it builds, without editing
    evaluate.py itself.

    Position-tracking, not split-aware by name: relies on (a)
    _score_forward_head calling generate_go_terms with each split's rows in
    that split's own order (pipeline/feature_extraction.py preserves this
    throughout) and (b) run_evaluation's own fixed loop order
    `for split_name in ("test", "val")` (pipeline/evaluate.py) -- so
    combined_context_list must be test_context + val_context, in that exact
    order, covering every row this forward_head will ever be asked to score
    across the whole run_evaluation() call this wrapper is installed for."""
    original = forward_head.generate_go_terms
    call_count = {"n": 0}

    def wrapped(sequences, known_go_terms_list=None, max_new_tokens=64, retrieved_context_list=None):
        n = len(sequences)
        start = call_count["n"]
        call_count["n"] += n
        batch_context = combined_context_list[start:start + n]
        return original(sequences, known_go_terms_list=known_go_terms_list, max_new_tokens=max_new_tokens,
                         retrieved_context_list=batch_context)

    forward_head.generate_go_terms = wrapped


if __name__ == "__main__":
    raise SystemExit(main())
