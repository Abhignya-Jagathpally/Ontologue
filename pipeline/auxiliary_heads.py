"""Auxiliary science heads: signal-peptide / subcellular-localization classifier.

Stage 8 of main.py. Per research_workspace/literature/05_architecture_novelty.md
(Section 3) and research_workspace/GUARDRAILS.md, this module builds a small
GENUINELY SUPERVISED classifier over embeddings (SignalP-6.0-style: PLM
encoder + a classification head trained on real localization labels), never
a signal read off raw attention weights -- GUARDRAILS.md records that exact
move ("N-terminal attention signal") as a confirmed positional-attention-sink
artifact, caught only by residue-swap/deletion controls.

We also explicitly do NOT build a contact-map or molecular-dynamics head
here -- see _note_skipped_structure_heads() below.

Flat function module (one small nn.Module for the head itself, per the
project's style in pipeline/config.py / pipeline/go_vocabulary.py).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from pipeline.config import log


class SignalPeptideHead(nn.Module):
    """Small supervised classifier over per-residue embeddings.

    SignalP 6.0 (Teufel et al. 2022) pairs a PLM encoder with a CRF decoder
    that labels each residue n-region/h-region/c-region/cleavage-site/none.
    We implement the simpler half of that recipe here -- a 2-layer MLP
    producing per-residue class logits -- and document the CRF as the
    natural next step rather than building it speculatively before there is
    real per-residue data to train it on (no per-residue embeddings are
    wired into `features` yet, see run_auxiliary_heads below). A true CRF
    would add a learned transition matrix enforcing that labels only
    transition n -> h -> c -> cleavage in order; the plain MLP here has no
    such structural consistency constraint, which is exactly what a later
    pass should add once real labels and real per-residue tensors exist.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, n_classes: int = 2):
        super().__init__()
        # input_dim: per-residue embedding width (e.g. ESM2 hidden size).
        # n_classes: 2 for binary signal-peptide-present/absent by default;
        # pass more for a full tripartite n/h/c-region + cleavage-site + none scheme.
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, residue_embeddings: torch.Tensor) -> torch.Tensor:
        # residue_embeddings: (batch, seq_len, input_dim) -> logits: (batch, seq_len, n_classes)
        return self.net(residue_embeddings)


def _note_skipped_structure_heads() -> None:
    """Print why no contact-map / molecular-dynamics head is built here."""
    print(
        "[auxiliary_heads] Deliberately NOT building a contact-map or molecular-dynamics "
        "auxiliary head: both are recorded as 'no signal' in research_workspace/GUARDRAILS.md "
        "(contact maps as a feature, MD features), and Section 4 of "
        "05_architecture_novelty.md recommends dropping structure-as-auxiliary-feature for "
        "Phase I. This is a deliberate decision, not an oversight."
    )


def _check_encoder(model: dict) -> Optional[Any]:
    """Defensively look up model['encoder']; model's exact shape is being
    built by a parallel agent, so treat every key as possibly missing."""
    if not isinstance(model, dict):
        print(f"[auxiliary_heads] model is not a dict (got {type(model)!r}) -- cannot look up an encoder")
        return None
    encoder = model.get("encoder")
    if encoder is None:
        print("[auxiliary_heads] model.get('encoder') is None -- no encoder available from the model stage yet")
        return None
    print(f"[auxiliary_heads] found model['encoder']: {type(encoder)!r}")
    return encoder


def _check_residue_embeddings(features: dict) -> Optional[torch.Tensor]:
    """Look for per-residue (not pooled) embeddings in `features`.

    As currently scoped (feature_extraction.extract_features +
    feature_selection.select_features), `features["train"]` carries only
    pooled per-protein embeddings of shape (n, hidden_dim), not per-residue
    tensors of shape (n, seq_len, hidden_dim). We check a couple of plausible
    key names defensively in case a later pass adds this, but do not assume
    it is there.
    """
    train_split = features.get("train", {}) if isinstance(features, dict) else {}
    for key in ("residue_embeddings", "per_residue_embeddings", "token_embeddings"):
        val = train_split.get(key)
        if val is not None:
            print(f"[auxiliary_heads] found per-residue embeddings under features['train']['{key}'], shape-like={getattr(val, 'shape', 'unknown')}")
            return val
    print(
        "[auxiliary_heads] No per-residue embeddings found in features['train'] "
        "(checked 'residue_embeddings', 'per_residue_embeddings', 'token_embeddings'). "
        "features['train']['embeddings'] is pooled per-protein, shape (n, hidden_dim), "
        "which is NOT sufficient to train a per-residue SignalPeptideHead."
    )
    return None


def _check_localization_labels(features: dict) -> Optional[Any]:
    """Look for subcellular-localization / signal-peptide labels.

    research_workspace/design_notes/DATA_SCHEMA_NOTES.md confirms
    `subcellular_location` exists per-row in the raw split rows produced by
    pipeline/data_preprocessing.py, but `features` (built by
    feature_extraction.extract_features + feature_selection.select_features)
    only carries `embeddings`, `go_ids`, and `protein_ids` per split -- the
    raw rows (and `subcellular_location`/`sequence`) are not threaded
    through. We check defensively in case a later pass adds them, but
    otherwise report the gap honestly instead of fabricating labels.
    """
    train_split = features.get("train", {}) if isinstance(features, dict) else {}
    for key in ("subcellular_location", "localization_labels", "raw_rows"):
        val = train_split.get(key)
        if val is not None:
            print(f"[auxiliary_heads] found localization-label source under features['train']['{key}']")
            return val
    print(
        "[auxiliary_heads] No subcellular_location / localization labels found in features['train'] "
        "(checked 'subcellular_location', 'localization_labels', 'raw_rows'). This field exists on the "
        "raw split rows from pipeline/data_preprocessing.py per DATA_SCHEMA_NOTES.md, but is not currently "
        "threaded through pipeline/feature_extraction.py / pipeline/feature_selection.py into `features`."
    )
    return None


def run_auxiliary_heads(model, features: dict, cfg: dict, out_dir) -> dict:
    """Entry point called by main.py Stage 8.

    Builds (architecture) a supervised SignalPeptideHead and trains it if,
    and only if, both per-residue embeddings and real localization labels
    are available. If not, runs cleanly, prints the honest gap, and returns
    a status dict rather than crashing or silently no-op'ing.
    """
    out_dir = Path(out_dir)
    log("auxiliary_heads", "Stage 8a: signal-peptide / subcellular-localization auxiliary head")

    _note_skipped_structure_heads()

    encoder = _check_encoder(model)
    residue_embeddings = _check_residue_embeddings(features)
    localization_labels = _check_localization_labels(features)

    hidden_dim = features.get("hidden_dim") if isinstance(features, dict) else None
    print(f"[auxiliary_heads] features['hidden_dim']={hidden_dim}")

    if residue_embeddings is None or localization_labels is None:
        reason = (
            "insufficient inputs yet: needs per-residue embeddings wired from feature_extraction "
            "and subcellular_location/signal-peptide labels wired from the raw split rows, in a later pass. "
            f"residue_embeddings_available={residue_embeddings is not None}, "
            f"localization_labels_available={localization_labels is not None}, "
            f"encoder_available={encoder is not None}."
        )
        print(f"[auxiliary_heads] STUB RESULT: {reason}")
        result = {"status": "insufficient_inputs", "reason": reason}
        print(f"[auxiliary_heads] returning {result}")
        return result

    # Reached only once per-residue embeddings + real labels exist. Build and
    # train the real head. n_classes=2 (signal-peptide present/absent) is a
    # placeholder choice; swap for the full SignalP 6.0 5-class scheme once
    # real curated labels (not just subcellular_location text) are wired in.
    input_dim = residue_embeddings.shape[-1]
    print(f"[auxiliary_heads] training SignalPeptideHead: input_dim={input_dim}")
    n_rows = len(localization_labels)
    print(f"[auxiliary_heads] usable labeled rows: {n_rows}")

    head = SignalPeptideHead(input_dim=input_dim, n_classes=2)
    # NOTE: a real training loop (optimizer, loss, residue-swap/deletion
    # controls per 05_architecture_novelty.md Section 3) belongs here once
    # the inputs above are actually non-None. Left as the next concrete
    # step rather than speculative code against data that does not exist yet.
    torch.save(head.state_dict(), out_dir / "signal_peptide_head_init.pt")
    result = {"status": "built_untrained", "n_rows": n_rows, "input_dim": input_dim}
    print(f"[auxiliary_heads] returning {result}")
    return result
