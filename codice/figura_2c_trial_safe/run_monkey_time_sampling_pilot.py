"""Paired held-out monkey Soft-Time experiment with one bounded Monte Carlo arm."""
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

from user_soft.loss import evaluate_soft
from user_soft.monkey_data import load_train_validation
from user_soft.rat_runner import atomic_json
from . import run_time_soft, soft_trial_safe
from .prepare_data import PROJECT, sha256
from .run_monkey_time_soft_3b import OUTPUT


PILOT = OUTPUT / 'heldout_sampling_pilot_seed_42'
DEVICE = torch.device('cuda:0')
STEPS = 10000
CHECKPOINTS = (500, 2000, 5000, STEPS)


def prepared(rows):
    return run_time_soft.prepare_windows({key: getattr(rows, key) for key in
                                          ('neural', 'time_id', 'trial_id', 'source_id')})


def temporal_weights(time_id, trial_id, anchors, *, time_offset=10):
    # Original candidate indices are sorted and each trial occupies a single block.
    _, counts = torch.unique_consecutive(trial_id, return_counts=True)
    start = torch.repeat_interleave(counts.cumsum(0) - counts, counts)[anchors]
    length = torch.repeat_interleave(counts, counts)[anchors]
    offsets = torch.arange(int(length.max()))[None, :]
    support = (start[:, None] + offsets).clamp_max(len(time_id) - 1)
    valid = (offsets < length[:, None]) & (support != anchors[:, None])
    delta = (time_id[support] - time_id[anchors, None] - time_offset).float()
    q = F.softmax((-0.5 * (delta / 2.).square()).masked_fill(~valid, -torch.inf), dim=1)
    return support, valid, q


def sampled_loss(model, data, candidates, anchors, positives, shared):
    encoded, inverse = torch.unique(torch.cat((anchors, positives, shared)), return_inverse=True)
    a, p, s = inverse.to(DEVICE).split((len(anchors), len(positives), len(shared)))
    z = F.normalize(soft_trial_safe._encode(model, data['windows'][candidates[encoded]].to(DEVICE)), dim=1)
    positive_similarity = (z[a] * z[p]).sum(1)
    scores = (z[a] @ z[s].T).masked_fill(a[:, None] == s[None, :], -torch.inf)
    log_z = scores.logsumexp(1) + math.log(len(candidates) / len(shared))
    return (log_z - positive_similarity).mean(), len(encoded)


def exact_result(model, data, candidates, anchors, *, time_offset=10):
    z = soft_trial_safe._encode(model, data['windows'][candidates].to(DEVICE))
    batch = {key: data[key][candidates] for key in ('time_id', 'trial_id')}
    return evaluate_soft(z, batch, (), mode='time_soft', time_offset=time_offset,
                         time_sigma=2., temperature=1., anchor_indices=anchors)


def sampled_update(model, data, candidates, anchors, rng, *, time_offset=10):
    support, _, q = temporal_weights(data['time_id'][candidates], data['trial_id'][candidates], anchors,
                                      time_offset=time_offset)
    # One uniform variate per anchor; inverse-CDF sampling excludes trailing masked entries.
    cdf = q.double().cumsum(1)
    draw = torch.rand((len(anchors), 1), dtype=torch.float64, generator=rng) * cdf[:, -1:]
    index = torch.searchsorted(cdf, draw.contiguous(), right=True)
    positives = support.gather(1, index).flatten()
    shared = torch.randperm(len(candidates), generator=rng)[:512]
    return sampled_loss(model, data, candidates, anchors, positives, shared)


def model_hash(model):
    return soft_trial_safe._data_hash(model.state_dict(), {})


def smoke(data, sampler, *, time_offset=10):
    torch.manual_seed(42)
    model = soft_trial_safe.make_model('transformer', 65, 4, DEVICE).eval()
    candidates, anchors = sampler.sample(512, torch.Generator().manual_seed(42))
    support, valid, q = temporal_weights(data['time_id'][candidates], data['trial_id'][candidates], anchors,
                                         time_offset=time_offset)
    gold = exact_result(model, data, candidates, anchors, time_offset=time_offset)
    torch.testing.assert_close(gold.Q.cpu().gather(1, support).masked_fill(~valid, 0), q)
    torch.testing.assert_close(q.sum(1), torch.ones(len(anchors)))
    assert (data['trial_id'][candidates][support][valid] ==
            data['trial_id'][candidates][anchors, None].expand_as(support)[valid]).all()
    positive = support.gather(1, q.argmax(1, keepdim=True)).flatten()
    assert (data['time_id'][candidates][positive] - data['time_id'][candidates][anchors] == time_offset).all()
    # With a complete reference pool and fixed positive, the two denominators agree exactly.
    all_ref, n = sampled_loss(model, data, candidates, anchors, positive, torch.arange(len(candidates)))
    z = F.normalize(soft_trial_safe._encode(model, data['windows'][candidates].to(DEVICE)), dim=1)
    sim = z[anchors.to(DEVICE)] @ z.T
    expected = sim.masked_fill(~gold.candidate_mask, -torch.inf).logsumexp(1) - sim[
        torch.arange(len(anchors), device=DEVICE), positive.to(DEVICE)]
    torch.testing.assert_close(all_ref, expected.mean())
    assert n == len(candidates)
    loss, used = sampled_update(model, data, candidates, anchors, torch.Generator().manual_seed(42001),
                                time_offset=time_offset)
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad.norm() > 0 for p in model.parameters() if p.grad is not None)
    return dict(full_union=n, sampled_encoded=used, checks=['sparse_Q_matches_original',
        'row_sums', 'same_trial', 'exact_offset', 'all_reference_matches_exact_denominator', 'finite_gradient'])


def fit(mode, data, sampler, source_hash, time_budget=None, *, time_offset=10, output_root=PILOT, seed=42):
    folder = output_root / mode
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'manifest.json').exists():
        record = json.loads((folder / 'manifest.json').read_text())
        if record['train_source_sha256'] != source_hash or record['time_offset'] != time_offset or record['seed'] != seed or any(
                sha256(folder / name) != digest for name, digest in record['artifacts'].items()):
            raise ValueError('Existing pilot does not match its provenance')
        return record
    torch.manual_seed(seed)
    model = soft_trial_safe.make_model('transformer', 65, 4, DEVICE).train()
    init_digest = model_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    batch_rng = torch.Generator().manual_seed(seed)
    draw_rng = torch.Generator().manual_seed(seed * 1000 + 1)
    checkpoints = {}
    history = []
    elapsed = 0.
    matched_step = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(f'START {mode}', flush=True)
    for step in range(1, STEPS + 1):
        tick = time.perf_counter()
        candidates, anchors = sampler.sample(512, batch_rng)
        if mode == 'sampled':
            loss, encoded = sampled_update(model, data, candidates, anchors, draw_rng, time_offset=time_offset)
        else:
            loss = exact_result(model, data, candidates, anchors, time_offset=time_offset).loss
            encoded = len(candidates)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu())
        elapsed += time.perf_counter() - tick
        if not math.isfinite(value):
            raise ValueError(f'Nonfinite loss at {step}')
        history.append((step, value, len(candidates), encoded, elapsed))
        crossing = time_budget is not None and matched_step is None and elapsed >= time_budget
        if crossing:
            matched_step = step
        if step in CHECKPOINTS or crossing:
            name = f'step_{step:05d}.pt'
            state = dict(mode=mode, step=step, active_seconds=elapsed, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), batch_rng=batch_rng.get_state(),
                         draw_rng=draw_rng.get_state(), cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(DEVICE))
            soft_trial_safe._save_checkpoint(folder / name, state)
            checkpoints[name] = sha256(folder / name)
        if step in (1, 100) or step % 500 == 0 or crossing:
            print(f'{mode} {step}/{STEPS} active_s={elapsed:.3f} loss={value:.6f} encoded={encoded}', flush=True)
    wall_seconds = time.perf_counter() - started
    if time_budget is not None and matched_step is None:
        raise ValueError('Full training finished before the sampled budget; matching criterion requires revision')
    with (folder / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('step', 'training_loss', 'candidate_union', 'encoded_windows', 'active_seconds'))
        writer.writerows(history)
    checkpoints['history.csv'] = sha256(folder / 'history.csv')
    record = dict(mode=mode, seed=seed, split='active_train', train_source_sha256=source_hash,
        steps=STEPS, architecture='transformer', embedding_dimension=4, time_offset=time_offset, time_sigma=2.,
        embedding_temperature=1., optimizer='Adam', learning_rate=3e-4, batch_size=512,
        eligible_train_anchors=len(sampler.eligible), init_sha256=init_digest,
        final_sha256=model_hash(model), final_batch_rng_sha256=hashlib.sha256(batch_rng.get_state().numpy().tobytes()).hexdigest(),
        active_seconds=elapsed, wall_seconds=wall_seconds, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        mean_distinct_encoded=float(np.mean([row[3] for row in history])),
        mean_full_union=float(np.mean([row[2] for row in history])),
        final100_loss=float(np.mean([row[1] for row in history[-100:]])),
        matched_full_step=matched_step, matched_budget_seconds=time_budget, artifacts=checkpoints)
    atomic_json(folder / 'manifest.json', record)
    return record


def train():
    torch.set_num_threads(1)
    if '3080' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Expected designated RTX 3080 device')
    PILOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(PILOT / 'train.lock'), timeout=0):
        rows = load_train_validation(PROJECT, 'active')['train']
        data = prepared(rows)
        sampler = run_time_soft.TimeSoftSampler(data['time_id'], data['trial_id'])
        tests = smoke(data, sampler)
        atomic_json(PILOT / 'smoke.json', tests)
        print('SMOKE PASSED', tests, flush=True)
        sampled = fit('sampled', data, sampler, rows.provenance['source_sha256'])
        full = fit('full', data, sampler, rows.provenance['source_sha256'], sampled['active_seconds'])
        assert sampled['init_sha256'] == full['init_sha256']
        assert sampled['final_batch_rng_sha256'] == full['final_batch_rng_sha256']
        assert all(r['init_sha256'] != r['final_sha256'] for r in (sampled, full))
        print('TRAIN COMPLETE', flush=True)


if __name__ == '__main__':
    train()
