"""Unit test for pipeline/data_balance.py's _class_weights: checks the
inverse-frequency and Cui et al. 2019 class-balanced weight arrays against
hand-computable expected values for a small synthetic vocabulary."""
from __future__ import annotations

import numpy as np

from pipeline.data_balance import _class_weights


def test_class_weights_matches_hand_computed_values():
    # Synthetic 3-term vocabulary with known counts out of n_rows=100.
    term_vocab = ["GO:1", "GO:2", "GO:3"]
    term_counts = {"GO:1": 10, "GO:2": 5, "GO:3": 1}
    n_rows = 100
    cb_beta = 0.99

    weights = _class_weights(term_vocab, term_counts, n_rows, cb_beta)

    # inverse_freq[j] = n_rows / (2 * max(count_j, 1))
    expected_inverse_freq = np.array([
        100 / (2 * 10),  # 5.0
        100 / (2 * 5),   # 10.0
        100 / (2 * 1),   # 50.0
    ])
    # effective_num[j] = (1 - cb_beta) / (1 - cb_beta ** count_j)
    expected_effective_num = np.array([
        (1 - 0.99) / (1 - 0.99 ** 10),  # ~0.10458290117591236
        (1 - 0.99) / (1 - 0.99 ** 5),   # ~0.2040401995838798
        (1 - 0.99) / (1 - 0.99 ** 1),   # 1.0
    ])

    assert set(weights.keys()) == {"inverse_freq", "effective_num"}
    assert np.isclose(weights["inverse_freq"], expected_inverse_freq).all()
    assert np.isclose(weights["effective_num"], expected_effective_num).all()


def test_class_weights_unseen_term_raises_on_effective_num():
    # A vocab term absent from term_counts gets count_j=0. inverse_freq's
    # max(count_j, 1) clamp handles that fine, but effective_num's
    # (1 - cb_beta) / (1 - cb_beta ** count_j) divides by (1 - cb_beta**0) ==
    # (1 - 1) == 0 -- a real ZeroDivisionError in the current implementation
    # (plain Python floats, not numpy, so no silent inf). This test pins
    # down that actual (if surprising) behavior rather than asserting a
    # fix, since production code is out of scope here.
    term_vocab = ["GO:unseen"]
    term_counts: dict = {}
    n_rows = 20
    cb_beta = 0.99

    try:
        _class_weights(term_vocab, term_counts, n_rows, cb_beta)
        assert False, "expected ZeroDivisionError for a term with count_j=0"
    except ZeroDivisionError:
        pass
