"""Non-learned, per-identity-bin hard blend of a retrieval arm and a learned
(neural) arm.

Flat function module (no classes), print-banner style -- see
pipeline/config.py and pipeline/evaluate.py for the style this project
follows.

Ported VERBATIM (same logic, not re-derived) from the sibling repo
Ontologue-PK's scripts/gogpt_blend_and_bootstrap.py (its DIAMOND_PREFERRED_BINS
/ NEURAL_PREFERRED_BINS constants, ~lines 62-67, and its hard-selection
np.where blend, ~lines 153-155). That script bootstrap-confirmed this rule
beats DIAMOND-transfer alone by Delta=+0.073 (Holm-surviving) when applied
there -- this module re-applies that SAME already-validated rule, it does
not re-derive or re-tune it.

Bin-label remap (why the constants below differ from Ontologue-PK's source)
-----------------------------------------------------------------------------
Ontologue-PK computed identity against train using its OWN 7-bin scheme:
    {"<30", "30-50", "50-80", "80-95", "95-99.9", "100", "no_hit"}
and keyed its rule as:
    DIAMOND_PREFERRED_BINS = {"<30", "30-50", "80-95", "95-99.9", "100"}
    NEURAL_PREFERRED_BINS  = {"no_hit", "50-80"}
i.e. DIAMOND wins on confident/high-identity bins (very low identity, where
a same-family/weak hit is still informative; and very high identity, where
the hit is essentially a near-duplicate), while the neural arm wins on
ambiguous bins (no hit at all, or the murky 50-80% range).

THIS repo (pipeline/data_preprocessing.py, configs/base.yaml
data.split.identity_bins) only has 5, coarser bins:
    {"lt30", "30_50", "50_80", "ge80", "no_hit"}
Ontologue-PK's three highest-confidence bins -- "80-95", "95-99.9", "100" --
all collapse into this repo's single "ge80" bin, and its "50-80" middle bin
maps directly onto this repo's "50_80". Preserving the SAME underlying
logic (DIAMOND wins on confident/high-identity bins, the neural arm wins on
ambiguous/no-hit bins) under this repo's coarser scheme therefore gives:
    DIAMOND_PREFERRED_BINS = {"lt30", "30_50", "ge80"}
    NEURAL_PREFERRED_BINS  = {"50_80", "no_hit"}
This is a relabeling onto an already-fixed, coarser bin scheme, not a new
decision -- every bin on the source list is still accounted for under the
same side of the rule.
"""
from __future__ import annotations

import numpy as np

DIAMOND_PREFERRED_BINS = {"lt30", "30_50", "ge80"}
NEURAL_PREFERRED_BINS = {"50_80", "no_hit"}


def hard_identity_bin_blend(S_diamond: np.ndarray, S_neural: np.ndarray, identity_bins: list) -> np.ndarray:
    """Non-learned per-identity-bin hard blend, ported from Ontologue-PK
    (bootstrap-confirmed Delta=+0.073 over DIAMOND alone, Holm-surviving),
    remapped onto this repo's 5-bin scheme. See module docstring for the
    remap rationale.
    """
    S_diamond = np.asarray(S_diamond)
    S_neural = np.asarray(S_neural)
    bins_arr = np.asarray(identity_bins)

    if S_diamond.shape != S_neural.shape or S_diamond.shape[0] != len(identity_bins):
        raise ValueError(
            "hard_identity_bin_blend: shape mismatch -- expected "
            f"S_diamond.shape == S_neural.shape == (len(identity_bins), n_terms) "
            f"(len(identity_bins)={len(identity_bins)}), got "
            f"S_diamond.shape={S_diamond.shape} S_neural.shape={S_neural.shape}"
        )

    use_diamond = np.isin(bins_arr, list(DIAMOND_PREFERRED_BINS))
    print(
        f"[blend] hard_identity_bin_blend: selecting diamond for {int(use_diamond.sum())}/{len(use_diamond)} "
        f"rows (diamond-preferred bins={sorted(DIAMOND_PREFERRED_BINS)}, "
        f"neural-preferred bins={sorted(NEURAL_PREFERRED_BINS)})"
    )
    return np.where(use_diamond[:, None], S_diamond, S_neural)
