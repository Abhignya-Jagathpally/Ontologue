"""Non-learned retrieval (DIAMOND/MMseqs2 nearest-neighbor) baselines.

Flat function module (no classes), print-banner style -- see
pipeline/config.py and pipeline/evaluate.py for the style this project
follows.

pipeline/data_preprocessing.py's homology-aware split already computes, per
test/val row, WHICH specific train row was its best identity hit (the
"best_hit_train_id" key clean_and_split() now returns). This module is the
missing piece that actually USES that mapping as a retrieval baseline: for
each eval row, transfer its best-hit train protein's GO annotations
verbatim as a binary score vector over the shared term vocabulary. This is
the textbook "DIAMOND transfer" baseline that pipeline/evaluate.py's other
scorers (mean_pool_baseline, triv3_baseline, forward_head) are meant to be
compared against.
"""
from __future__ import annotations

import numpy as np


def diamond_transfer_baseline(
    eval_rows: list[dict],
    train_rows_by_id: dict[str, dict],
    best_hit_train_id: dict[str, str],
    term_vocab: list[str],
) -> np.ndarray:
    """Transfer each eval row's best-hit train protein's go_ids as a binary
    score vector over term_vocab.

    eval_rows: the test or val rows, in the order to be scored (each must
        carry an "id" matching the keys used in best_hit_train_id).
    train_rows_by_id: {train_row_id: train_row_dict} -- train_row_dict must
        carry a "go_ids" list (pipeline/data_preprocessing.py already
        normalizes this field on every kept row).
    best_hit_train_id: {eval_row_id: best_hit_train_row_id_or_None} -- from
        clean_and_split()'s "best_hit_train_id" split dict. None (or a key
        simply missing, or naming a train row that doesn't exist in
        train_rows_by_id) means "no hit" -> an all-zero row.
    term_vocab: shared GO term vocabulary (order defines score-matrix
        columns, matching pipeline/evaluate.py's scorer convention).

    Returns an (len(eval_rows), len(term_vocab)) float32 ndarray, score 1.0
    for every GO id the best-hit protein has that's in term_vocab, 0.0
    elsewhere -- same shape/dtype convention as every other scorer in
    pipeline/evaluate.py (e.g. _score_mean_pool, _score_triv3).
    """
    term_index = {term: i for i, term in enumerate(term_vocab)}
    n = len(eval_rows)
    n_terms = len(term_vocab)
    scores = np.zeros((n, n_terms), dtype=np.float32)

    no_hit_count = 0
    for i, row in enumerate(eval_rows):
        row_id = row.get("id")
        hit_id = best_hit_train_id.get(row_id) if row_id is not None else None
        hit_row = train_rows_by_id.get(hit_id) if hit_id is not None else None
        if hit_row is None:
            no_hit_count += 1
            continue
        for go_id in hit_row.get("go_ids") or []:
            col = term_index.get(go_id)
            if col is not None:
                scores[i, col] = 1.0

    print(
        f"[retrieval_baselines] diamond_transfer_baseline: scored {n} rows -> "
        f"matrix shape {scores.shape}; {no_hit_count}/{n} rows had no best hit "
        "(scored as all-zero)"
    )
    return scores
