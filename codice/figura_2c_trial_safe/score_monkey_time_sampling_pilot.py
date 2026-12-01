"""Score the paired active-monkey pilot with frozen, trial-disjoint probes."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from user_soft.data import assert_disjoint
from user_soft.monkey_data import load_test_for_export, load_train_validation
from user_soft.monkey_downstream import KNN_NEIGHBORS, RIDGE_ALPHA_GRID
from user_soft.rat_runner import atomic_json
from . import run_time_soft, soft_trial_safe
from .prepare_data import PROJECT, sha256
from .run_monkey_time_sampling_pilot import DEVICE, PILOT, STEPS, exact_result, model_hash, prepared


def as_unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@torch.no_grad()
def embed(model, rows, split_data, keep):
    indices = torch.from_numpy(np.flatnonzero(keep))
    z = torch.cat([F.normalize(soft_trial_safe._encode(model, split_data['windows'][chunk].to(DEVICE)),
                               dim=1).cpu() for chunk in indices.split(1024)])
    if z.shape != (int(keep.sum()), 4) or not np.allclose(z.norm(dim=1).numpy(), 1, atol=1e-6):
        raise ValueError(f'Unexpected latent geometry on {rows.split}')
    return z.numpy().astype(np.float64)


def fit_decoders(train_z, train_y, valid_z, valid_y):
    scores, models = [], []
    for alpha in RIDGE_ALPHA_GRID:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train_z, train_y)
        scores.append(float(r2_score(valid_y, model.predict(valid_z))))
        models.append(model)
    winner = int(np.argmax(scores))
    # Euclidean nearest neighbours on double-precision unit vectors have identical cosine ordering.
    # Use the exact tree search to keep the 83k-reference / 15k-query matrix out of memory.
    return models[winner], cKDTree(as_unit(train_z)), dict(ridge_alpha=RIDGE_ALPHA_GRID[winner],
        validation_r2_by_alpha=dict(zip(map(str, RIDGE_ALPHA_GRID), scores)))


def predictions(decoders, x, train_y, train_direction):
    ridge, tree, _ = decoders
    _, neighbors = tree.query(as_unit(x), k=KNN_NEIGHBORS, eps=0., workers=1)
    votes = np.stack([(train_direction[neighbors] == c).sum(1) for c in range(8)], axis=1)
    return ridge.predict(x), train_y[neighbors].mean(1), votes.argmax(1)


def metrics(y, d, ridge, knn, direction):
    result = dict(knn36_direction_accuracy=float(accuracy_score(d, direction)),
                  knn36_direction_balanced_accuracy=float(balanced_accuracy_score(d, direction)))
    for label, pred in (('ridge', ridge), ('knn36', knn)):
        result[label + '_position_xy_r2'] = float(r2_score(y, pred, multioutput='uniform_average'))
        result[label + '_median_euclidean_position_error_cm'] = float(np.median(np.linalg.norm(y - pred, axis=1)))
    return result


@torch.no_grad()
def probes(model, data, batches):
    ce, entropies = [], []
    for candidates, anchors in batches:
        result = exact_result(model, data, candidates, anchors)
        assert result.valid_rows.all()
        q = result.Q
        ce.append(float(result.loss))
        entropies.append(float(-(q * q.clamp_min(torch.finfo(q.dtype).tiny).log()).sum(1).mean()))
    return dict(probe_exact_ce_mean=float(np.mean(ce)), probe_target_entropy_mean=float(np.mean(entropies)),
                probe_exact_kl_mean=float(np.mean(ce) - np.mean(entropies)), probe_exact_ce_by_batch=ce)


def read_fit(mode):
    root = PILOT / mode
    record = json.loads((root / 'manifest.json').read_text())
    if record['steps'] != STEPS or any(sha256(root / name) != digest for name, digest in record['artifacts'].items()):
        raise ValueError(f'Failed verification: {mode}')
    with (root / 'history.csv').open(newline='', encoding='utf-8') as stream:
        hist = list(csv.DictReader(stream))
    if [int(r['step']) for r in hist] != list(range(1, STEPS + 1)):
        raise ValueError('Missing updates')
    return record, hist


def score():
    torch.set_num_threads(1)
    rows = load_train_validation(PROJECT, 'active')
    data = {s: prepared(r) for s, r in rows.items()}
    masks = {s: r.valid_mask for s, r in rows.items()}
    train_y = rows['train'].position_xy[masks['train']].astype(np.float64)
    train_d = rows['train'].direction[masks['train']]
    valid_y = rows['valid'].position_xy[masks['valid']].astype(np.float64)
    sampler = run_time_soft.TimeSoftSampler(data['train']['time_id'], data['train']['trial_id'])
    probe_seed = 42002
    rng = torch.Generator().manual_seed(probe_seed)
    batches = [sampler.sample(512, rng) for _ in range(8)]
    probe_digest = hashlib.sha256()
    for candidates, anchors in batches:
        for tensor in (candidates, anchors):
            probe_digest.update(tensor.numpy().tobytes())
    sampled, sh = read_fit('sampled')
    full, fh = read_fit('full')
    assert sampled['init_sha256'] == full['init_sha256']
    assert sampled['final_batch_rng_sha256'] == full['final_batch_rng_sha256']
    assert [r['candidate_union'] for r in sh] == [r['candidate_union'] for r in fh]
    assert sampled['train_source_sha256'] == full['train_source_sha256'] == rows['train'].provenance['source_sha256']
    matched = full['matched_full_step']
    assert float(fh[matched - 2]['active_seconds']) < sampled['active_seconds'] <= float(fh[matched - 1]['active_seconds'])
    cases = (('sampled_10000', 'sampled', STEPS, sh), ('full_matched_time', 'full', matched, fh),
             ('full_10000', 'full', STEPS, fh))
    evaluators, results, archives = {}, {}, {}
    for key, mode, step, history in cases:
        ckpt = PILOT / mode / f'step_{step:05d}.pt'
        checkpoint = torch.load(ckpt, weights_only=True, map_location='cpu')
        assert checkpoint['step'] == step and checkpoint['mode'] == mode
        model = soft_trial_safe.make_model('transformer', 65, 4, DEVICE).eval()
        model.load_state_dict(checkpoint['model'])
        if step == STEPS:
            assert model_hash(model) == (sampled if mode == 'sampled' else full)['final_sha256']
        z_train = embed(model, rows['train'], data['train'], masks['train'])
        z_valid = embed(model, rows['valid'], data['valid'], masks['valid'])
        decoders = fit_decoders(z_train, train_y, z_valid, valid_y)
        evaluators[key] = model, decoders
        pred = predictions(decoders, z_valid, train_y, train_d)
        results[key] = dict(mode=mode, step=step, active_seconds=checkpoint['active_seconds'],
            checkpoint_sha256=sha256(ckpt), mean_distinct_encoded=float(np.mean(
                [int(r['encoded_windows']) for r in history[:step]])),
            final100_training_loss=float(np.mean([float(r['training_loss']) for r in history[step-100:step]])),
            decoder=decoders[2], valid=metrics(valid_y, rows['valid'].direction[masks['valid']], *pred),
            **probes(model, data['train'], batches))
    # All decoder choices are fixed above, before loading the TEST source.
    rows['test'] = load_test_for_export(PROJECT, 'active')
    assert_disjoint(rows)
    masks['test'] = rows['test'].valid_mask
    test_data = prepared(rows['test'])
    test_y = rows['test'].position_xy[masks['test']].astype(np.float64)
    test_d = rows['test'].direction[masks['test']]
    archives.update(test_position_xy=test_y, test_direction=test_d, test_source_id=rows['test'].source_id[masks['test']])
    for key, (model, decoders) in evaluators.items():
        x = embed(model, rows['test'], test_data, masks['test'])
        ridge, knn, direction = predictions(decoders, x, train_y, train_d)
        results[key]['test'] = metrics(test_y, test_d, ridge, knn, direction)
        archives.update({key + '_ridge_xy': ridge, key + '_knn36_xy': knn, key + '_knn36_direction': direction})
    np.savez_compressed(PILOT / 'heldout_predictions.npz', **archives)
    score_path = PILOT / 'results.json'
    atomic_json(score_path, dict(cases=results, device=torch.cuda.get_device_name(DEVICE), seed=42,
        sources={s: r.provenance for s, r in rows.items()},
        support={s: dict(trials=len(np.unique(r.trial_id)), windows=int(masks[s].sum()),
            sha256=hashlib.sha256(r.source_id[masks[s]].tobytes()).hexdigest()) for s, r in rows.items()},
        evaluated_centers='strict [-5,+4] interior on all decoder splits',
        fit_windows='original 10-bin trial-clamped input, TRAIN anchors with valid same-trial +10',
        position_unit='cm; native XY, unchanged; project figure3b axis convention',
        knn='36 TRAIN neighbours, uniform, cosine, fixed from existing monkey protocol',
        ridge='TRAIN-only scaler and regression; alpha chosen by VALID uniform XY R2 before opening TEST',
        exact_probe=dict(split='train', batches=8, anchors_per_batch=512, seed=probe_seed,
                         index_sha256=probe_digest.hexdigest(), dropout='eval', objective='original full CE'),
        code_sha256={p.name:sha256(p) for p in (Path(__file__), Path(__file__).with_name(
            'run_monkey_time_sampling_pilot.py'), Path(run_time_soft.__file__), Path(soft_trial_safe.__file__))}))
    table = PILOT / 'heldout_comparison.csv'
    flat = [dict(case=key, step=r['step'], active_seconds=r['active_seconds'], mean_encoded=r['mean_distinct_encoded'],
        final100_training_loss=r['final100_training_loss'], exact_probe_ce=r['probe_exact_ce_mean'],
        exact_probe_kl=r['probe_exact_kl_mean'], **r['test']) for key, r in results.items()]
    with table.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    files = [score_path, table, PILOT / 'heldout_predictions.npz', PILOT / 'smoke.json',
             PILOT / 'sampled/manifest.json', PILOT / 'full/manifest.json']
    atomic_json(PILOT / 'verified_sha256.json', {p.relative_to(PILOT).as_posix(): sha256(p) for p in files})
    print(table.read_text(), flush=True)


if __name__ == '__main__':
    score()
