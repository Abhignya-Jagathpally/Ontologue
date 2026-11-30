"""Observed-label BCE controls; unknown annotations are not biological negatives."""
import numpy as np
import torch


def observed_bce_sample(forced, vocabulary_size, draws, rng):
    """Always include union of batch positives; sample remaining labels uniformly."""
    if draws < 1 or vocabulary_size < 1 or any(t < 0 or t >= vocabulary_size for t in forced):
        raise ValueError('Invalid vocabulary or sample budget')
    remainder = [t for t in range(vocabulary_size) if t not in forced]
    n = min(draws, len(remainder))
    picked = rng.sample(remainder, n)
    inclusion = dict.fromkeys(forced, 1.0)
    if n:
        inclusion.update(dict.fromkeys(picked, n / len(remainder)))
    return set(inclusion), inclusion


def initialize_prior(model, frequency):
    """Small readout weights; prevalence-based bias from training records only."""
    frequency = np.asarray(frequency, dtype=np.float32)
    if np.any((frequency < 0) | (frequency > 1)):
        raise ValueError('Invalid training prevalence')
    p = np.clip(frequency, 1e-4, 1-1e-4)
    with torch.no_grad():
        torch.nn.init.normal_(model.classifier.weight, std=0.02)
        model.bias.copy_(torch.as_tensor(np.log(p / (1-p)), device=model.bias.device))
