"""Training-objective loss(es) for addressing GO-term class imbalance.

Per goal.md, imbalance is addressed through the training objective, not by
switching which metric gets reported (see pipeline/data_balance.py, which
only measures imbalance and writes class-weight arrays). This module holds
the loss itself.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    """Multi-label focal loss (Lin et al. 2017) for BCE-with-logits-style targets."""

    def __init__(self, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits, targets: (batch, n_terms)
        # bce_per_elem = -log(p_t), computed stably via the logits directly
        # rather than through sigmoid(logits) + log(), which can over/underflow.
        bce_per_elem = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # (batch, n_terms)
        p_t = torch.exp(-bce_per_elem)  # p_t = sigmoid(logits) if target==1 else 1-sigmoid(logits)
        focal_weight = (1 - p_t) ** self.gamma  # (batch, n_terms)
        loss = focal_weight * bce_per_elem  # (batch, n_terms)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
