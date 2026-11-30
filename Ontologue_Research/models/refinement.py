"""Reference mathematical kernel, not a trained Ontologue model.

Inputs are topologically ordered, ancestor-closed baseline scores and
train-only, standardized term-specific evidence. No data loading or fitting
of biological profiles is implemented here.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class HierarchyRefinement(nn.Module):
    def __init__(self, parents, feature_dim, max_odds=4.0):
        super().__init__()
        self.parents = tuple(tuple(p) for p in parents)
        if not self.parents or any(
            j < 0 or j >= i for i, ps in enumerate(self.parents) for j in ps
        ):
            raise ValueError('Parents must precede children in topological order')
        if max_odds <= 1 or not math.isfinite(max_odds):
            raise ValueError('max_odds must be finite and greater than one')
        self.max_log_odds = math.log(max_odds)
        self.evidence = nn.Linear(feature_dim, 1, bias=False)
        nn.init.zeros_(self.evidence.weight)

    def forward(self, baseline, features, reliability):
        if baseline.ndim != 2 or baseline.shape[1] != len(self.parents):
            raise ValueError('baseline must have shape [batch, terms]')
        if features.shape != (*baseline.shape, self.evidence.in_features):
            raise ValueError('features must have shape [batch, terms, features]')
        if reliability.shape != baseline.shape:
            raise ValueError('reliability must match baseline')
        if not all(torch.isfinite(a).all() for a in (baseline, features, reliability)):
            raise ValueError('Non-finite input; represent unavailable evidence explicitly')
        if ((baseline < 0) | (baseline > 1) | (reliability < 0) | (reliability > 1)).any():
            raise ValueError('baseline and reliability must be in [0,1]')
        delta = self.max_log_odds * reliability * torch.tanh(self.evidence(features).squeeze(-1))
        scores, conditionals = [], []
        ones = torch.ones_like(baseline[:, 0])
        for i, ps in enumerate(self.parents):
            old_cap = baseline[:, ps].amin(dim=1) if ps else ones
            if (baseline[:, i] > old_cap + 1e-7).any():
                raise ValueError(f'Baseline violates hierarchy at term index {i}')
            cap = torch.stack([scores[j] for j in ps], dim=1).amin(dim=1) if ps else ones
            q = (baseline[:, i] / torch.where(old_cap > 0, old_cap, ones)).clamp(0, 1)
            odds_factor = delta[:, i].exp()
            updated = q * odds_factor / (1 - q + q * odds_factor)
            scores.append(cap * updated)
            conditionals.append(updated)
        return torch.stack(scores, dim=1), torch.stack(conditionals, dim=1), delta


def masked_branch_loss(conditionals, targets, observed, weights=None):
    """Verified conditional targets only; missing annotations carry no loss.

    Caller must establish known parents and valid, evidence-qualified child
    positive or explicit negative. Dated acquisition outcomes need a separate
    task and must not be passed as biological negatives.
    """
    if targets.shape != conditionals.shape or observed.shape != conditionals.shape:
        raise ValueError('Target and mask shapes must match conditional scores')
    if observed.dtype != torch.bool or not observed.any():
        raise ValueError('A nonempty boolean observation mask is required')
    p, y = conditionals[observed], targets[observed]
    if not torch.isfinite(p).all() or ((y != 0) & (y != 1)).any():
        raise ValueError('Observed targets must be binary and scores finite')
    loss = F.binary_cross_entropy(p, y.to(p.dtype), reduction='none')
    if weights is None:
        return loss.mean()
    if weights.shape != conditionals.shape:
        raise ValueError('Weight shape must match scores')
    w = weights[observed]
    if not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('Weights must be finite, nonnegative, with positive total')
    return (w * loss).sum() / w.sum()
