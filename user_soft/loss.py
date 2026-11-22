"""Encoder-independent reconstruction and controlled stable soft objective."""
from dataclasses import dataclass
import hashlib
import json
import math
import torch
import torch.nn.functional as F
from . import legacy_infonce, legacy_batch_similarity


def _positive(value, name):
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _validate(batch, specs):
    if not specs:
        raise ValueError("specs cannot be empty")
    count = None
    for spec in specs:
        value = batch[spec['key']]
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError("metadata must be finite tensors")
        if value.ndim not in (1, 2):
            raise ValueError("metadata must have shape N or NxD")
        if count is not None and len(value) != count:
            raise ValueError("metadata cardinalities differ")
        count = len(value)
        weight = float(spec.get('weight', 1.))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("weights must be finite and nonnegative")
    if sum(float(s.get('weight', 1.)) for s in specs) <= 0:
        raise ValueError("at least one weight must be positive")
    return count


def fit_distance_scales(batch, specs, *, split='train', source_ids=None):
    """Fit deterministic distance bounds on TRAIN or an explicit full recording."""
    if split not in ('train', 'full_recording'):
        raise ValueError("distance scales require train or explicit full_recording scope")
    count = _validate(batch, specs)
    if not count:
        raise ValueError("train metadata cannot be empty")
    scales = []
    for spec in specs:
        values = batch[spec['key']].detach().cpu().double()
        geometry = spec.get('geometry', 'continuous').lower()
        if geometry == 'temporal':
            scale = float(values.max() - values.min())
        elif geometry in ('continuous', 'euclidean'):
            if values.ndim == 1:
                values = values[:, None]
            p = 2. if geometry == 'euclidean' else float(spec.get('p', 2.))
            _positive(p, 'p')
            scale = float(torch.linalg.vector_norm(values.max(0).values-values.min(0).values, ord=p))
        elif geometry == 'categorical':
            scale = 1.
        elif geometry == 'circular':
            scale = int(spec.get('num_labels', 8))/2.
        else:
            raise ValueError(f"unsupported geometry {geometry}")
        constant = scale == 0
        scales.append(dict(key=spec['key'], geometry=geometry, scale=1. if constant else scale, constant=constant))
    if source_ids is None:
        raise ValueError("exact training source_ids are required for provenance")
    ids = source_ids.detach().cpu().tolist() if isinstance(source_ids, torch.Tensor) else list(source_ids)
    native_ids = []
    for value in ids:
        numeric = float(value)
        if not math.isfinite(numeric) or numeric != int(value):
            raise ValueError("training source_ids must be finite integers")
        native_ids.append(int(value))
    ids = native_ids
    if len(ids) != count:
        raise ValueError("training source_ids cardinality mismatch")
    id_hash = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    return dict(split=split,
                policy=('train_range_or_feature_bounding_box_no_clipping' if split == 'train'
                        else 'full_recording_range_or_feature_bounding_box_no_clipping'),
                scales=scales,
                train_id_sha256=id_hash if split == 'train' else None,
                full_recording_id_sha256=id_hash if split == 'full_recording' else None,
                train_count=count if split == 'train' else None,
                full_recording_count=count if split == 'full_recording' else None,
                specs=[dict(s) for s in specs])


@dataclass
class SoftResult:
    loss: torch.Tensor
    Q: torch.Tensor
    P: torch.Tensor
    W: torch.Tensor
    log_W: torch.Tensor
    valid_rows: torch.Tensor
    candidate_mask: torch.Tensor
    trial_id: torch.Tensor | None = None

    def diagnostics(self):
        def summarize(distribution, prefix):
            p = distribution.detach()[self.valid_rows]
            entropy = -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(1)
            concentration = p.square().sum(1)
            return {prefix+'_entropy_mean': float(entropy.mean()),
                    prefix+'_effective_neighbors_mean': float(entropy.exp().mean()),
                    prefix+'_concentration_mean': float(concentration.mean()),
                    prefix+'_inverse_participation_mean': float(concentration.reciprocal().mean()),
                    prefix+'_top1_mean': float(p.max(1).values.mean())}
        out = dict(valid_rows=int(self.valid_rows.sum()), skipped_rows=int((~self.valid_rows).sum()),
                   candidate_count_min=int(self.candidate_mask.sum(1).min()),
                   candidate_count_max=int(self.candidate_mask.sum(1).max()),
                   W_min=float(self.W.min()), W_max=float(self.W.max()),
                   W_row_mass_mean=float(self.W.sum(1).mean()))
        if self.valid_rows.any():
            out.update(summarize(self.Q, 'Q')); out.update(summarize(self.P, 'P'))
        if self.trial_id is not None:
            cross = self.trial_id[:, None] != self.trial_id[None, :]
            out['cross_trial_Q_mass_mean'] = float((self.Q.detach()*cross).sum(1)[self.valid_rows].mean()) if self.valid_rows.any() else 0.
        return out


def evaluate_soft(z, batch, specs, version='soft_v1_stable', scales=None,
                  temperature=.1, metadata_temperature=.5, candidate_mask=None, empty_rows='error',
                  allow_full_recording_scales=False, *, mode='behavior', anchor_indices=None,
                  time_offset=10, time_sigma=2.):
    """Return loss and diagnostic distributions without changing the encoder."""
    if version not in ('soft_v1_frozen', 'soft_v1_stable'):
        raise ValueError("unknown soft version")
    if z.ndim != 2 or not len(z) or not torch.isfinite(z).all():
        raise ValueError("z must be finite nonempty NxD")
    if mode in ('time_soft', 'time_behavior_soft'):
        if version != 'soft_v1_stable' or candidate_mask is not None:
            raise ValueError("time_soft uses stable Soft with only self excluded from P")
        behavior_scale = None
        if mode == 'time_behavior_soft':
            expected = [dict(key='behavior', geometry='euclidean', weight=1.)]
            valid_scopes = ('train', 'full_recording') if allow_full_recording_scales else ('train',)
            if (list(specs) != expected or scales is None or scales.get('specs') != expected
                    or scales.get('split') not in valid_scopes):
                raise ValueError('time_behavior_soft requires the original Position + Direction scale')
            behavior_scale = float(scales['scales'][0]['scale'])
            _positive(behavior_scale, 'behavior scale')
            _positive(metadata_temperature, 'metadata_temperature')
        return _evaluate_time_soft(z, batch, anchor_indices, temperature, time_offset, time_sigma,
                                   behavior_scale=behavior_scale, metadata_temperature=metadata_temperature)
    if mode != 'behavior' or anchor_indices is not None:
        raise ValueError("unknown mode or anchors supplied to behavior mode")
    if _validate(batch, specs) != len(z):
        raise ValueError("metadata and embedding cardinality mismatch")
    _positive(temperature, 'temperature'); _positive(metadata_temperature, 'metadata_temperature')
    if empty_rows not in ('error', 'skip'):
        raise ValueError("empty_rows must be error or skip")
    n = len(z)
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    if candidate_mask is not None:
        if version == 'soft_v1_frozen':
            raise ValueError("frozen version supports original diagonal exclusion only")
        if candidate_mask.shape != (n,n) or candidate_mask.dtype != torch.bool:
            raise ValueError("candidate_mask must be boolean NxN")
        mask &= candidate_mask.to(z.device)
    device_batch = {k: v.detach().to(z.device) if isinstance(v, torch.Tensor) else v for k,v in batch.items()}
    if version == 'soft_v1_frozen':
        similarity = legacy_batch_similarity.batch_structured_similarity_from_specs(
            device_batch, specs, tau=metadata_temperature, normalize=True).detach().to(z.dtype)
        loss = legacy_infonce.soft_contrastive_loss(z, similarity, temperature=temperature)
        W = similarity.masked_fill(~mask, 0)
        mass = W.sum(1, keepdim=True)
        valid = mass[:,0] > 1e-8
        Q = W/mass.clamp_min(1e-8)
        log_W = similarity.log().masked_fill(~mask, -torch.inf)
    else:
        valid_scope = (scales is not None and scales.get('split') == 'train')
        full_scope = (allow_full_recording_scales and scales is not None
                      and scales.get('split') == 'full_recording')
        if not (valid_scope or full_scope) or scales.get('specs') != [dict(s) for s in specs]:
            raise ValueError("stable version requires matching TRAIN scales or explicitly allowed full-recording scales")
        if len(scales['scales']) != len(specs):
            raise ValueError("scale cardinality mismatch")
        distance = torch.zeros((n,n), device=z.device, dtype=z.dtype)
        total = sum(float(s.get('weight',1.)) for s in specs)
        for spec, scale in zip(specs, scales['scales']):
            _positive(scale['scale'], 'distance scale')
            component = legacy_batch_similarity.batch_distance_from_spec(device_batch, spec).to(z.dtype)
            if not torch.isfinite(component).all():
                raise ValueError("nonfinite distance")
            distance += (float(spec.get('weight',1.))/total)*component/scale['scale']
        log_W = (-distance/metadata_temperature).masked_fill(~mask, -torch.inf).detach()
        valid = mask.any(1)
        if not valid.all() and empty_rows == 'error':
            raise ValueError("rows without valid candidates")
        if not valid.any():
            raise ValueError("no valid candidate rows")
        safe_log_W = torch.where(valid[:,None], log_W, torch.zeros_like(log_W))
        Q = F.softmax(safe_log_W, 1).masked_fill(~mask, 0).detach()
        W = log_W.exp()
    logits = legacy_infonce.pairwise_cosine_logits(z, temperature).masked_fill(~mask,-torch.inf)
    safe_logits = torch.where(mask.any(1)[:,None], logits, torch.zeros_like(logits))
    log_P = F.log_softmax(safe_logits, 1)
    P = log_P.exp().masked_fill(~mask, 0)
    if version == 'soft_v1_stable':
        safe_log_P = log_P.masked_fill(~mask, 0)
        loss = -(Q*safe_log_P).sum(1)[valid].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite stable soft loss")
    return SoftResult(loss,Q,P,W,log_W,valid,mask,device_batch.get('trial_id'))


def validate_time_soft_parameters(time_offset, time_sigma):
    if not isinstance(time_offset, int) or isinstance(time_offset, bool) or time_offset < 1:
        raise ValueError("time_offset must be a positive integer number of bins")
    _positive(time_sigma, 'time_sigma')


def _evaluate_time_soft(z, batch, anchor_indices, temperature, time_offset, time_sigma, *,
                        behavior_scale=None, metadata_temperature=.5):
    validate_time_soft_parameters(time_offset, time_sigma)
    _positive(temperature, 'temperature')
    time_id, trial_id = (batch[key].detach().to(z.device) for key in ('time_id', 'trial_id'))
    for field in (time_id, trial_id):
        if field.shape != (len(z),) or field.dtype != torch.long:
            raise ValueError("time_soft requires int64 time_id and trial_id per candidate")
    candidates = torch.arange(len(z), device=z.device)
    anchors = candidates if anchor_indices is None else anchor_indices.to(z.device)
    if (anchors.ndim != 1 or anchors.dtype != torch.long or not len(anchors)
            or torch.any((anchors < 0) | (anchors >= len(z)))):
        raise ValueError("anchor_indices must be nonempty valid candidate indices")

    mask = anchors[:, None] != candidates[None, :]
    same_trial = trial_id[anchors, None] == trial_id[None, :]
    residual = time_id[None, :] - time_id[anchors, None] - time_offset
    positive_mask = mask & same_trial
    valid = (positive_mask & (residual == 0)).any(dim=1)
    if not valid.all():
        raise ValueError("every time_soft anchor needs the exact offset in its own trial")
    log_W = -0.5 * (residual.to(z.dtype) / time_sigma).square()
    log_W = log_W.masked_fill(residual == 0, 0).masked_fill(~positive_mask, -torch.inf)
    Q = F.softmax(log_W, dim=1)
    if behavior_scale is not None:
        behavior = batch['behavior'].detach().to(device=z.device, dtype=z.dtype)
        if behavior.shape != (len(z), 3) or not torch.isfinite(behavior).all():
            raise ValueError('behavior must contain position, right and left per candidate')
        distance = torch.cdist(behavior[anchors], behavior, p=2) / behavior_scale
        log_behavior = (-distance / metadata_temperature).masked_fill(~mask, -torch.inf)
        Q = 0.5 * Q + 0.5 * F.softmax(log_behavior, dim=1)
        # The mixture has no single unnormalized kernel.
        log_W = Q.log()
    logits = legacy_infonce.pairwise_cosine_logits(z, temperature, anchor_indices=anchors)
    log_P = F.log_softmax(logits.masked_fill(~mask, -torch.inf), dim=1)
    loss = -(Q * log_P.masked_fill(~mask, 0)).sum(dim=1).mean()
    return SoftResult(loss, Q, log_P.exp(), log_W.exp(), log_W, valid, mask,
                      trial_id if anchor_indices is None else None)


def soft_v1_frozen(z, batch, specs, **kwargs):
    return evaluate_soft(z,batch,specs,version='soft_v1_frozen',**kwargs)


def soft_v1_stable(z, batch, specs, **kwargs):
    return evaluate_soft(z,batch,specs,version='soft_v1_stable',**kwargs)
