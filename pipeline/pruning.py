"""Pruning interface stub -- deferred entirely for Phase I.

Per research_workspace/literature/04_quant_pruning.md section 3/4: pruning
(structured or unstructured) is not implemented in this repo. There is no
VRAM/latency bottleneck motivating it (2x H100 96GB, plenty of headroom for
an ESM2-3B encoder), and the GUARDRAILS.md capacity-ladder finding -- 8M->3B
ESM2 barely moves the MP-vs-PK ranking -- suggests compression is unlikely to
change which architecture wins either, so running pruning experiments now
would burn GPU time (shared with other users on this machine) without being
a credible lever on this project's actual scientific question.

This module defines only the interface two future pruning approaches would
need, per the literature review's recommendation for whenever Phase II
(website/serving deployment) makes pruning worth revisiting:
  - unstructured (magnitude/Hessian/activation-based sparsity): SparseGPT
    (Frantar & Alistarh, 2023) or Wanda (Sun et al., 2023) -- one-shot,
    no retraining, but needs sparse-matmul kernels for a real speedup (on
    dense tensor cores it mainly saves storage, not FLOPs).
  - structured (removing whole attention heads/MLP channels/layers):
    LLM-Pruner (Ma et al., 2023) -- gives real speedup on any hardware but
    is coarser and usually needs short recovery fine-tuning afterward.

Neither function below touches `model` or runs any pruning -- both just
report the deferral so calling code has a stable interface to call against
once this is revisited, without silently doing nothing or crashing.
"""
from __future__ import annotations

from pipeline.config import log

DEFERRAL_REASON = (
    "Pruning is deferred entirely for Phase I per "
    "research_workspace/literature/04_quant_pruning.md (section 3/4): no VRAM/"
    "latency bottleneck on 2x H100 96GB, and GUARDRAILS.md's capacity-ladder "
    "finding (8M->3B ESM2 barely moves the MP-vs-PK ranking) suggests "
    "compression won't change which architecture wins either -- not a "
    "credible lever on this project's scientific question yet."
)


def prune_unstructured(model, cfg: dict) -> dict:
    """Interface stub for unstructured (magnitude/Hessian/activation) pruning.

    Does not touch `model`. When this is revisited for Phase II serving,
    implement via SparseGPT (Frantar & Alistarh, 2023, arXiv:2301.00774) or
    Wanda (Sun et al., 2023, arXiv:2306.11695) -- both one-shot, no
    retraining, but need a sparse-matmul kernel to turn the sparsity into an
    actual speedup rather than just a storage saving.
    """
    log("pruning", "prune_unstructured called -- DEFERRED for Phase I, model left untouched")
    print(f"[pruning] reason: {DEFERRAL_REASON}")
    print("[pruning] see: SparseGPT (arXiv:2301.00774) / Wanda (arXiv:2306.11695) for Phase II")
    return {
        "status": "deferred",
        "reason": DEFERRAL_REASON,
        "see": "research_workspace/literature/04_quant_pruning.md",
    }


def prune_structured(model, cfg: dict) -> dict:
    """Interface stub for structured (head/channel/layer) pruning.

    Does not touch `model`. When this is revisited for Phase II serving,
    implement via LLM-Pruner (Ma et al., 2023, arXiv:2305.11627) -- gives a
    real speedup on ordinary dense kernels but is coarser than unstructured
    sparsity and typically needs a short recovery fine-tuning pass after
    pruning.
    """
    log("pruning", "prune_structured called -- DEFERRED for Phase I, model left untouched")
    print(f"[pruning] reason: {DEFERRAL_REASON}")
    print("[pruning] see: LLM-Pruner (arXiv:2305.11627) for Phase II")
    return {
        "status": "deferred",
        "reason": DEFERRAL_REASON,
        "see": "research_workspace/literature/04_quant_pruning.md",
    }
