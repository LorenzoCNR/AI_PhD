"""Explicit temporal and neural positives with a shared TRAIN reference pool."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class HybridBatch:
    anchors: torch.Tensor
    positives: torch.Tensor
    negatives: torch.Tensor
    negative_mask: torch.Tensor
    encode_indices: torch.Tensor
    anchor_offsets: torch.Tensor
    positive_offsets: torch.Tensor
    negative_offsets: torch.Tensor


@dataclass(frozen=True)
class HybridSoftResult:
    loss: torch.Tensor
    Q: torch.Tensor
    P: torch.Tensor


def temporal_choices(trial_ids, time_ids, offset=10):
    """Find both signed offsets on strict, unshifted within-trial window centers."""
    if len(trial_ids) != len(time_ids) or not len(trial_ids) or offset < 1:
        raise ValueError("Expected aligned nonempty trial/time IDs and a positive offset")
    keys = [(int(trial), int(time)) for trial, time in zip(trial_ids, time_ids)]
    index = {key: row for row, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("Duplicate trial/time IDs")
    choices = torch.tensor([[index.get((trial, time - offset), -1),
                             index.get((trial, time + offset), -1)] for trial, time in keys])
    if (choices < 0).all(dim=1).any():
        raise ValueError("A window has no eligible temporal positive")
    return choices


def draw_anchors_and_positives(temporal, neighbors, generator, batch_size):
    anchors = torch.randint(len(temporal), (batch_size,), generator=generator)
    temporal_candidates = temporal[anchors]
    side = torch.randint(2, (batch_size, 1), generator=generator)
    preferred = temporal_candidates.gather(1, side)
    fallback = temporal_candidates.gather(1, 1 - side)
    temporal_positive = torch.where(preferred >= 0, preferred, fallback)
    return anchors, torch.cat((temporal_positive, neighbors[anchors]), dim=1)


def compose_shared_batch(anchors, positives, negatives, n_windows):
    """Align a single negative pool and mask collisions independently per anchor."""
    if anchors.ndim != 1 or positives.ndim != 2 or positives.shape[0] != len(anchors):
        raise ValueError("Expected one row of positives per anchor")
    if not len(anchors) or not positives.shape[1] or negatives.ndim != 1 or not len(negatives):
        raise ValueError("Expected nonempty anchor, positive and negative sets")
    flat = torch.cat((anchors, positives.flatten(), negatives))
    if flat.min() < 0 or flat.max() >= n_windows:
        raise ValueError("Window ID outside the support")
    sorted_positives = positives.sort(dim=1).values
    if (positives == anchors[:, None]).any() or (sorted_positives.diff(dim=1) == 0).any():
        raise ValueError("Positive rows must be distinct and exclude the anchor")
    if len(torch.unique(negatives)) != len(negatives):
        raise ValueError("Sample the shared pool without replacement")

    # The last column is a sink for IDs absent from the negative pool.
    absent = len(negatives)
    negative_column = torch.full((n_windows,), absent, dtype=torch.long)
    negative_column[negatives] = torch.arange(absent)
    collisions = negative_column[torch.cat((anchors[:, None], positives), dim=1)]
    negative_mask = torch.ones((len(anchors), absent + 1), dtype=torch.bool)
    negative_mask.scatter_(1, collisions, False)

    encode_indices, remap = torch.unique(flat, sorted=True, return_inverse=True)
    anchor_offsets, positive_offsets, negative_offsets = remap.split(
        (len(anchors), positives.numel(), len(negatives))
    )
    return HybridBatch(anchors, positives, negatives, negative_mask[:, :absent].contiguous(),
                       encode_indices, anchor_offsets, positive_offsets.reshape_as(positives), negative_offsets)


def draw_shared_batch(temporal, neighbors, generator, batch_size=512, negative_count=512):
    """Sample from strict TRAIN by row, independently of position and direction."""
    if temporal.ndim != 2 or temporal.shape[1] != 2 or neighbors.ndim != 2 or len(neighbors) != len(temporal):
        raise ValueError("Expected aligned temporal and neural candidate tables")
    if batch_size < 1 or not 1 <= negative_count <= len(temporal):
        raise ValueError("Invalid batch size or negative count")
    anchors, positives = draw_anchors_and_positives(temporal, neighbors, generator, batch_size)
    negatives = torch.randperm(len(temporal), generator=generator)[:negative_count]
    return compose_shared_batch(anchors, positives, negatives, len(temporal))


def positive_target(neural_distances, behavior_distances, beta, neural_temperature=0.1, rho=0.5):
    """Build Q on the temporal column plus the ordered cross-trial neighbors."""
    if neural_distances.ndim != 2 or not all(neural_distances.shape):
        raise ValueError("Expected a nonempty two-dimensional neural distance table")
    if neural_temperature <= 0 or not 0 <= rho <= 1 or beta < 0:
        raise ValueError("Invalid target temperature, beta or temporal mass")
    with torch.no_grad():
        logits = -neural_distances / neural_temperature
        if beta:
            if behavior_distances is None or behavior_distances.shape != neural_distances.shape:
                raise ValueError("Behavior distances must match the neural support")
            logits = logits - beta * behavior_distances
        Q_NB = (1 - rho) * F.softmax(logits, dim=1)
        Q = torch.cat((torch.full_like(Q_NB[:, :1], rho), Q_NB), dim=1)
        if not torch.allclose(Q.sum(dim=1), torch.ones_like(Q[:, 0])):
            raise ValueError("Each target row must have unit mass")
    return Q


def evaluate_hybrid_soft(z, batch, positive_Q, temperature=0.5):
    """Compute CE(Q, P) on positives followed by the shared negative columns."""
    if z.ndim != 2 or z.shape[0] != len(batch.encode_indices) or temperature <= 0:
        raise ValueError("Expected one embedding per distinct window and positive temperature")
    if positive_Q.shape != batch.positive_offsets.shape:
        raise ValueError("Positive weights must align with the positive columns")
    z = F.normalize(z, dim=-1)
    anchors = z[batch.anchor_offsets.to(z.device)]
    positives = z[batch.positive_offsets.to(z.device)]
    negatives = z[batch.negative_offsets.to(z.device)]
    positive_logits = torch.einsum("bd,bkd->bk", anchors, positives) / temperature
    negative_logits = (anchors @ negatives.T / temperature).masked_fill(
        ~batch.negative_mask.to(z.device), -torch.inf
    )
    log_P = F.log_softmax(torch.cat((positive_logits, negative_logits), dim=1), dim=1)
    Q = F.pad(positive_Q.detach().to(device=z.device, dtype=z.dtype), (0, len(batch.negatives)))
    # Zero target mass times a masked log-probability must contribute exactly zero.
    safe_log_P = log_P.masked_fill(Q == 0, 0)
    loss = -(Q * safe_log_P).sum(dim=1).mean()
    return HybridSoftResult(loss, Q, log_P.exp())
