"""Soft-Time with a softmax over transformed Gaussian affinities."""

import torch
import torch.nn.functional as F

from .legacy_infonce import pairwise_cosine_logits
from .loss import SoftResult, validate_time_soft_parameters


NAME = 'softmax_gaussian_logits_time'


def temporal_affinities(time_id, trial_id, anchors, *, time_offset, time_sigma, dtype):
    support = anchors[:, None] != torch.arange(len(time_id), device=time_id.device)[None, :]
    same_trial = trial_id[anchors, None] == trial_id[None, :]
    residual = time_id[None, :] - time_id[anchors, None] - time_offset
    own_trial = support & same_trial
    weights = torch.exp(-.5 * (residual.to(dtype) / time_sigma).square()).masked_fill(~own_trial, 0)
    return weights, support, own_trial, residual


def evaluate_gaussian_logits(z, batch, specs, *, mode, anchor_indices, scales, temperature,
                            time_offset, time_sigma, metadata_temperature,
                            allow_full_recording_scales):
    if mode != 'time_soft' or specs or scales is not None:
        raise ValueError('The Gaussian-logit target is defined only for Time')
    validate_time_soft_parameters(time_offset, time_sigma)
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    time_id = batch['time_id'].detach().to(z.device)
    trial_id = batch['trial_id'].detach().to(z.device)
    anchors = anchor_indices.to(z.device)
    weights, support, own_trial, residual = temporal_affinities(
        time_id, trial_id, anchors, time_offset=time_offset, time_sigma=time_sigma, dtype=z.dtype)
    valid = (own_trial & (residual == 0)).any(dim=1)
    if not valid.all():
        raise ValueError('Every anchor must have its exact offset in the same trial')
    log_weights = ((2 * weights - 1) / temperature).masked_fill(~support, -torch.inf)
    q = F.softmax(log_weights, dim=1)
    logits = pairwise_cosine_logits(z, temperature, anchor_indices=anchors)
    log_p = F.log_softmax(logits.masked_fill(~support, -torch.inf), dim=1)
    loss = -(q * log_p.masked_fill(~support, 0)).sum(dim=1).mean()
    return SoftResult(loss, q, log_p.exp(), log_weights.exp(), log_weights, valid, support, None)
