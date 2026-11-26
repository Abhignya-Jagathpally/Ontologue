"""Pure statistical helpers: Holm-Bonferroni p-value correction and
bootstrap percentile confidence intervals.

Ported as plain module-level functions from
Ontologue-PK/ontologue/scoring.py (`holm_adjust`, `percentile_ci`).
numpy/scipy only -- no Ontologue-PK imports, no other dependency on this
repo's own modules, so later waves can reuse these for any paired-model
comparison (e.g. forward_head vs mean_pool_baseline across seeds/strata)
without pulling in the rest of pipeline/evaluate.py.
"""
from __future__ import annotations

import numpy as np


def holm_adjust(p_values):
    """Holm step-down adjusted p-values.

    Standard Holm-Bonferroni correction for multiple comparisons: sort the
    m p-values ascending, multiply the i-th smallest by (m - i), then take
    a running maximum (enforced monotonicity) and clip at 1.0. Less
    conservative than plain Bonferroni (which would multiply every
    p-value by m unconditionally) while still controlling the family-wise
    error rate.

    Args:
        p_values: array-like of raw p-values, length m.
    Returns:
        np.ndarray of adjusted p-values, same order/length as the input.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.asarray([], dtype=float)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


def percentile_ci(x, lo: float = 2.5, hi: float = 97.5):
    """Bootstrap-style percentile confidence interval.

    Takes an array of bootstrap-replicate statistics (e.g. Fmax computed
    on `n_boot` resampled-with-replacement draws of the test set) and
    returns the (lo, hi) percentile bounds -- the standard percentile-CI
    construction, no normality assumption. Non-finite values (NaN/inf,
    e.g. from a replicate where a metric was undefined) are dropped before
    computing percentiles.

    Args:
        x: array-like of bootstrap replicate values.
        lo: lower percentile (default 2.5, i.e. a 95% CI's lower bound).
        hi: upper percentile (default 97.5).
    Returns:
        (lo_value, hi_value) tuple of floats; (nan, nan) if `x` has no
        finite values.
    """
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(arr, lo)), float(np.percentile(arr, hi)))
