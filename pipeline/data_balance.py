"""Report per-GO-term frequency on the training split, and compute class
weights for use in the training loss.

Flat function module (no classes), print-instrumented per this project's
style. Per goal.md, imbalance is addressed through the training objective
(loss function), not by switching which metric gets reported -- see
pipeline/losses.py for the loss side. This module only measures imbalance
and writes out the weight arrays a loss can use.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.config import log


def _class_weights(term_vocab: list, term_counts: dict, n_rows: int, cb_beta: float) -> dict:
    """Compute inverse-frequency and class-balanced (Cui et al. 2019) weight
    arrays, both ordered to match term_vocab (one entry per vocab index)."""
    vocab_size = len(term_vocab)
    inverse_freq = np.zeros(vocab_size, dtype=np.float64)
    effective_num = np.zeros(vocab_size, dtype=np.float64)
    for j, term in enumerate(term_vocab):
        count_j = term_counts.get(term, 0)
        # Standard inverse-class-frequency weighting, usable as a BCE pos_weight.
        inverse_freq[j] = n_rows / (2 * max(count_j, 1))
        # Class-balanced loss weighting (Cui et al. 2019, "Class-Balanced Loss
        # Based on Effective Number of Samples").
        effective_num[j] = (1 - cb_beta) / (1 - cb_beta ** count_j)
    return {"inverse_freq": inverse_freq, "effective_num": effective_num}


def report_balance(splits: dict, cfg: dict) -> dict:
    """Compute per-GO-term frequency on splits["train"], write class-weight
    arrays for the training loss, and write a JSON report."""
    train_rows = splits["train"]
    n_rows = len(train_rows)
    log("data_balance", f"computing label frequency over {n_rows} train rows")

    term_counts: dict = {}
    for row in train_rows:
        for term in row.get("go_ids") or []:
            term_counts[term] = term_counts.get(term, 0) + 1
    n_terms = len(term_counts)
    print(f"[data_balance] distinct GO terms observed in train: {n_terms}")

    sorted_by_count = sorted(term_counts.items(), key=lambda kv: kv[1], reverse=True)
    most_frequent = sorted_by_count[:5]
    least_frequent = sorted_by_count[-5:] if len(sorted_by_count) >= 5 else sorted_by_count
    print(f"[data_balance] most frequent terms: {most_frequent}")
    print(f"[data_balance] least frequent terms: {least_frequent}")

    # Vocabulary order must match pipeline/train.py's _build_term_vocab:
    # sorted(distinct GO ids across the train split), alphabetical.
    term_vocab = sorted(term_counts.keys())

    cb_beta = cfg["train"].get("imbalance", {}).get("cb_beta", 0.999)
    print(f"[data_balance] computing class weights over {len(term_vocab)} vocab terms (cb_beta={cb_beta})")
    weights = _class_weights(term_vocab, term_counts, n_rows, cb_beta)

    output_dir = Path(cfg["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = output_dir / "class_weights.npz"
    np.savez(
        weights_path,
        inverse_freq=weights["inverse_freq"],
        effective_num=weights["effective_num"],
        term_vocab=np.array(term_vocab, dtype=object),
    )
    print(f"[data_balance] wrote class weights to {weights_path}")

    class_weight_summary = {
        "inverse_freq": {
            "min": float(weights["inverse_freq"].min()) if len(term_vocab) else None,
            "max": float(weights["inverse_freq"].max()) if len(term_vocab) else None,
            "mean": float(weights["inverse_freq"].mean()) if len(term_vocab) else None,
        },
        "effective_num": {
            "min": float(weights["effective_num"].min()) if len(term_vocab) else None,
            "max": float(weights["effective_num"].max()) if len(term_vocab) else None,
            "mean": float(weights["effective_num"].mean()) if len(term_vocab) else None,
        },
    }

    report_path = output_dir / "data_balance_report.json"
    summary = {
        "n_train_rows": n_rows,
        "n_distinct_go_terms": n_terms,
        "most_frequent_terms": most_frequent,
        "least_frequent_terms": least_frequent,
        "cb_beta": cb_beta,
        "class_weights_path": str(weights_path),
        "class_weight_summary": class_weight_summary,
    }

    with report_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"[data_balance] wrote balance report to {report_path}")

    return summary
