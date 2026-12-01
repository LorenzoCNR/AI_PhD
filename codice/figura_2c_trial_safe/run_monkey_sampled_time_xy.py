"""Train sampled Soft Time + XY on the frozen active-monkey TRAIN split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
import torch.nn.functional as F

from user_soft.loss import evaluate_soft, fit_distance_scales
from user_soft.monkey_data import load_train_validation
from user_soft.rat_runner import atomic_json
from . import run_time_soft, soft_trial_safe
from .prepare_data import PROJECT, sha256
from .run_monkey_heldout_cebra import OUTPUT
from .run_monkey_time_sampling_pilot import (
    CHECKPOINTS, DEVICE, STEPS, model_hash, prepared, temporal_weights,
)


CASE = 'soft_sampled_time_xy'
SPECS = ({'key': 'position_xy', 'geometry': 'euclidean'},)
TEMPERATURE_XY = .5


def sample_position(position, anchors, scale, rng):
    """Draw exactly from the original XY soft affinity by rejection sampling."""
    positives = torch.empty_like(anchors)
    pending = torch.arange(len(anchors))
    while len(pending):
        source = anchors[pending]
        # Shift the uniform draw by one at each anchor to exclude that row.
        candidate = torch.randint(len(position) - 1, (len(pending),), generator=rng)
        candidate += candidate >= source
        distance = torch.linalg.vector_norm(position[source] - position[candidate], dim=1)
        accepted = torch.rand(len(pending), generator=rng) < torch.exp(-distance / (scale * TEMPERATURE_XY))
        positives[pending[accepted]] = candidate[accepted]
        pending = pending[~accepted]
    return positives


def draw_indices(data, position, scale, candidates, anchors, time_rng, position_rng):
    support, _, q = temporal_weights(data['time_id'][candidates], data['trial_id'][candidates], anchors)
    cdf = q.double().cumsum(1)
    draw = torch.rand((len(anchors), 1), dtype=torch.float64, generator=time_rng) * cdf[:, -1:]
    time_positive = support.gather(1, torch.searchsorted(cdf, draw.contiguous(), right=True)).flatten()
    shared = torch.randperm(len(candidates), generator=time_rng)[:512]
    position_positive = sample_position(position[candidates], anchors, scale, position_rng)
    return time_positive, position_positive, shared


def sampled_loss(model, data, candidates, anchors, time_positive, position_positive, shared):
    indices = torch.cat((anchors, time_positive, position_positive, shared))
    encoded, inverse = torch.unique(indices, return_inverse=True)
    a, t, b, s = inverse.to(DEVICE).split((len(anchors),) * 3 + (len(shared),))
    windows = data['windows'][candidates[encoded]].to(DEVICE)
    z = F.normalize(soft_trial_safe._encode(model, windows), dim=1)
    weighted_positive = (z[a] * (.5 * z[t] + .5 * z[b])).sum(1)
    scores = (z[a] @ z[s].T).masked_fill(a[:, None] == s[None, :], -torch.inf)
    log_z = scores.logsumexp(1) + math.log(len(candidates) / len(shared))
    return (log_z - weighted_positive).mean(), len(encoded)


def exact_result(model, data, position, scales, candidates, anchors):
    z = soft_trial_safe._encode(model, data['windows'][candidates].to(DEVICE))
    batch = {key: data[key][candidates] for key in ('time_id', 'trial_id')}
    temporal = evaluate_soft(z, batch, (), mode='time_soft', time_offset=10, time_sigma=2.,
                             temperature=1., anchor_indices=anchors)
    xy = position[candidates].to(DEVICE)
    distance = torch.cdist(xy[anchors], xy)
    position_logits = -distance / (scales['scales'][0]['scale'] * TEMPERATURE_XY)
    q_position = position_logits.masked_fill(~temporal.candidate_mask, -torch.inf).softmax(1)
    q = .5 * temporal.Q + .5 * q_position
    torch.testing.assert_close(q.sum(1), torch.ones(len(anchors), device=DEVICE))
    entropy = -(q * q.clamp_min(torch.finfo(q.dtype).tiny).log()).sum(1).mean()
    log_p = temporal.P.clamp_min(torch.finfo(q.dtype).tiny).log()
    return -(q * log_p).sum(1).mean(), entropy


def smoke(data, sampler, position, scales):
    scale = scales['scales'][0]['scale']
    toy = torch.tensor([[0., 0.], [1., 0.], [3., 0.]])
    toy_anchors = torch.zeros(20000, dtype=torch.long)
    draw = sample_position(toy, toy_anchors, 3., torch.Generator().manual_seed(42))
    observed = (draw == 1).float().mean()
    expected = torch.softmax(-torch.tensor([1., 3.]) / (3. * TEMPERATURE_XY), dim=0)[0]
    torch.testing.assert_close(observed, expected, atol=.015, rtol=0.)
    assert not (draw == 0).any()

    torch.manual_seed(42)
    model = soft_trial_safe.make_model('transformer', 65, 4, DEVICE).eval()
    candidates, anchors = sampler.sample(512, torch.Generator().manual_seed(42))
    rng = torch.Generator().manual_seed(42001)
    indices = draw_indices(data, position, scale, candidates, anchors, rng, torch.Generator().manual_seed(42003))
    time_positive, position_positive, shared = indices
    assert (data['trial_id'][candidates[anchors]] == data['trial_id'][candidates[time_positive]]).all()
    assert (anchors != time_positive).all() and (anchors != position_positive).all()
    assert len(torch.unique(shared)) == 512
    with torch.no_grad():
        full = torch.arange(len(candidates))
        loss, used = sampled_loss(model, data, candidates, anchors, time_positive, position_positive, full)
        z = F.normalize(soft_trial_safe._encode(model, data['windows'][candidates].to(DEVICE)), dim=1)
        scores = z[anchors] @ z.T
        row = torch.arange(len(anchors))
        positive_scores = .5 * scores[row, time_positive] + .5 * scores[row, position_positive]
        scores[row, anchors] = -torch.inf
        torch.testing.assert_close(loss, (scores.logsumexp(1) - positive_scores).mean())
        assert used == len(candidates)
        ce, entropy = exact_result(model, data, position, scales, candidates, anchors)
        assert torch.isfinite(ce) and 0 <= entropy <= ce
    before = model_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss, encoded = sampled_loss(model, data, candidates, anchors, *indices)
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad.norm() > 0 for p in model.parameters() if p.grad is not None)
    optimizer.step()
    assert before != model_hash(model)
    return dict(toy_observed=float(observed), toy_expected=float(expected), ce_exact=float(ce),
                target_entropy=float(entropy), finite_gradient=True, parameters_changed=True,
                first_batch_encoded=encoded, trial_check=True, full_reference_check=True)


def fit(rows, data, sampler, position, scales, folder):
    path = folder / 'manifest.json'
    source_hash = rows.provenance['source_sha256']
    if path.exists():
        record = json.loads(path.read_text())
        if record['train_source_sha256'] != source_hash or record['steps'] != STEPS or any(
                sha256(folder / name) != digest for name, digest in record['artifacts'].items()):
            raise ValueError('Existing sampled Soft fit failed verification')
        return record
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = soft_trial_safe.make_model('transformer', 65, 4, DEVICE).train()
    init_digest = model_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    batch_rng = torch.Generator().manual_seed(42)
    time_rng = torch.Generator().manual_seed(42001)
    position_rng = torch.Generator().manual_seed(42003)
    scale = scales['scales'][0]['scale']
    history, artifacts = [], {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = 0.
    print(f'START {CASE}', flush=True)
    for step in range(1, STEPS + 1):
        tick = time.perf_counter()
        candidates, anchors = sampler.sample(512, batch_rng)
        indices = draw_indices(data, position, scale, candidates, anchors, time_rng, position_rng)
        loss, encoded = sampled_loss(model, data, candidates, anchors, *indices)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu())
        elapsed += time.perf_counter() - tick
        if not math.isfinite(value):
            raise ValueError(f'Nonfinite loss at step {step}')
        history.append((step, value, len(candidates), encoded, elapsed))
        if step in CHECKPOINTS:
            name = f'step_{step:05d}.pt'
            soft_trial_safe._save_checkpoint(folder / name, dict(step=step, model=model.state_dict(),
                optimizer=optimizer.state_dict(), batch_rng=batch_rng.get_state(), time_rng=time_rng.get_state(),
                position_rng=position_rng.get_state(), cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(DEVICE), active_seconds=elapsed))
            artifacts[name] = sha256(folder / name)
        if step == 1 or step % 500 == 0:
            print(f'{CASE} {step}/{STEPS} active_s={elapsed:.2f} loss={value:.6f} encoded={encoded}', flush=True)
    if init_digest == model_hash(model):
        raise ValueError('Unchanged parameters')
    with (folder / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('step', 'training_loss', 'candidate_union', 'encoded_windows', 'active_seconds'))
        writer.writerows(history)
    artifacts['history.csv'] = sha256(folder / 'history.csv')
    record = dict(seed=42, steps=STEPS, train_source_sha256=source_hash, architecture='transformer',
        output_dimension=4, time_offset=10, time_sigma=2., embedding_temperature=1.,
        metadata_temperature=TEMPERATURE_XY, scales=scales, target_weights={'time': .5, 'position_xy': .5},
        batch_size=512, shared_references=512, learning_rate=3e-4, optimizer='Adam',
        active_seconds=elapsed, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        mean_distinct_encoded=float(np.mean([r[3] for r in history])),
        first100_loss=float(np.mean([r[1] for r in history[:100]])),
        final100_loss=float(np.mean([r[1] for r in history[-100:]])),
        init_sha256=init_digest, final_sha256=model_hash(model),
        final_batch_rng_sha256=hashlib.sha256(batch_rng.get_state().numpy().tobytes()).hexdigest(),
        code_sha256=sha256(Path(__file__)), artifacts=artifacts)
    atomic_json(path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = load_train_validation(PROJECT, 'active')['train']
    data = prepared(rows)
    position = torch.as_tensor(rows.position_xy, dtype=torch.float32)
    scales = fit_distance_scales({'position_xy': position}, SPECS, source_ids=data['source_id'])
    sampler = run_time_soft.TimeSoftSampler(data['time_id'], data['trial_id'])
    folder = OUTPUT / CASE
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / 'train.lock'), timeout=0):
        if args.smoke:
            result = smoke(data, sampler, position, scales)
            atomic_json(folder / 'smoke.json', result)
            print('SMOKE PASSED', result, flush=True)
        else:
            fit(rows, data, sampler, position, scales, folder)


if __name__ == '__main__':
    main()
