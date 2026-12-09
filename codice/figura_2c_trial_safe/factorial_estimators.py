"""Factorial estimators for a fixed masked candidate pool.

Scores have shape (anchors, candidates). Q and the mask refer to exactly
that pool. The shared sample is drawn uniformly without replacement from its
slots, and self slots are excluded per anchor.
"""
import math
import torch


def factorial_loss(scores, target, mask, positive, denominator, generator, sample_size=512):
    if scores.shape != target.shape or scores.shape != mask.shape:
        raise ValueError('scores, target and mask must have identical shape')
    if not torch.allclose(target.sum(1), torch.ones_like(target.sum(1)), atol=1e-5):
        raise ValueError('Q rows must sum to one')
    if torch.any(target.masked_select(~mask) != 0):
        raise ValueError('Q assigns mass to masked candidates')
    if positive == 'exact':
        attraction = (target * scores).sum(1)
    elif positive == 'sampled':
        selected = torch.multinomial(target, 1, generator=generator)
        attraction = scores.gather(1, selected).squeeze(1)
    else:
        raise ValueError('unknown positive estimator')
    if denominator == 'full':
        log_z = scores.masked_fill(~mask, -torch.inf).logsumexp(1)
    elif denominator == 'reduced':
        count = scores.shape[1]
        size = min(sample_size, count)
        shared = torch.randperm(count, device=scores.device, generator=generator)[:size]
        sampled_scores = scores[:, shared].masked_fill(~mask[:, shared], -torch.inf)
        if not torch.isfinite(sampled_scores).any(dim=1).all():
            raise ValueError('no valid candidate in sampled denominator')
        log_z = sampled_scores.logsumexp(1) + math.log(count / size)
    else:
        raise ValueError('unknown denominator estimator')
    return (log_z - attraction).mean()
