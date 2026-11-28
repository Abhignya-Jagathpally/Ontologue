"""Unit test for pipeline/blend.py's hard_identity_bin_blend: checks that
every identity bin named in DIAMOND_PREFERRED_BINS picks the DIAMOND score
and every bin named in NEURAL_PREFERRED_BINS picks the neural score."""
from __future__ import annotations

import numpy as np

from pipeline.blend import (
    DIAMOND_PREFERRED_BINS,
    NEURAL_PREFERRED_BINS,
    hard_identity_bin_blend,
    interlabelgo_dynamic_blend,
)


def test_hard_identity_bin_blend_selects_diamond_or_neural_per_bin():
    # One row per bin name referenced by either constant, in a fixed order.
    all_bins = sorted(DIAMOND_PREFERRED_BINS) + sorted(NEURAL_PREFERRED_BINS)
    n_rows = len(all_bins)
    n_terms = 4

    # DIAMOND scores are all 1s, neural scores are all 2s, so the blended
    # value at each row unambiguously tells us which arm was picked.
    S_diamond = np.ones((n_rows, n_terms), dtype=np.float64)
    S_neural = np.full((n_rows, n_terms), 2.0, dtype=np.float64)

    blended = hard_identity_bin_blend(S_diamond, S_neural, all_bins)

    assert blended.shape == (n_rows, n_terms)
    for row_idx, bin_name in enumerate(all_bins):
        if bin_name in DIAMOND_PREFERRED_BINS:
            assert np.array_equal(blended[row_idx], S_diamond[row_idx]), (
                f"row {row_idx} (bin={bin_name!r}) should pick DIAMOND's value"
            )
        else:
            assert bin_name in NEURAL_PREFERRED_BINS
            assert np.array_equal(blended[row_idx], S_neural[row_idx]), (
                f"row {row_idx} (bin={bin_name!r}) should pick the neural value"
            )


def test_hard_identity_bin_blend_covers_every_constant_bin_name():
    # Sanity check on the test fixture itself: the two constants must be
    # disjoint so every bin has an unambiguous expected arm.
    assert DIAMOND_PREFERRED_BINS.isdisjoint(NEURAL_PREFERRED_BINS)


def test_hard_identity_bin_blend_shape_mismatch_raises():
    S_diamond = np.ones((2, 3))
    S_neural = np.full((2, 3), 2.0)
    identity_bins = ["lt30"]  # length mismatch vs. the (2, 3) arrays
    try:
        hard_identity_bin_blend(S_diamond, S_neural, identity_bins)
        assert False, "expected a ValueError for mismatched shapes"
    except ValueError:
        pass


def test_interlabelgo_dynamic_high_id_favors_homology():
    S_h = np.ones((2, 3))
    S_n = np.full((2, 3), 2.0)
    out = interlabelgo_dynamic_blend(S_h, S_n, [100.0, 0.0])
    assert out[0, 0] < out[1, 0]
    assert abs(float(out[1, 0]) - 2.0) < 1e-5
