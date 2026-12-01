"""Score both Time lags with the frozen active-monkey decoding protocol."""
from __future__ import annotations

import hashlib
import json

from filelock import FileLock
import numpy as np
import torch

from user_soft.data import assert_disjoint
from user_soft.monkey_data import load_test_for_export, load_train_validation
from user_soft.rat_runner import atomic_json
from . import run_monkey_heldout_cebra as cebra_runner
from . import run_monkey_time_sampling_pilot as soft_runner
from . import soft_trial_safe
from .prepare_data import PROJECT, sha256
from .run_monkey_time_lag_100ms import OUTPUT, TIME_OFFSET
from .score_monkey_sampled_time_xy import verified_record, write_csv
from .score_monkey_time_sampling_pilot import embed, fit_decoders, metrics, predictions


def baseline():
    folder = cebra_runner.OUTPUT
    hashes = json.loads((folder / 'verified_sha256.json').read_text())
    record = folder / 'results.json'
    if sha256(record) != hashes[record.name]:
        raise ValueError('The archived 10-ms evaluation has changed')
    return json.loads(record.read_text())


def neural_autocorrelation(neural, trial_id, lag):
    # Center each channel over within-trial aligned pairs, then aggregate channels.
    valid = trial_id[:-lag] == trial_id[lag:]
    a = neural[:-lag][valid].astype(np.float64)
    b = neural[lag:][valid].astype(np.float64)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    correlation = (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    return float(np.median(correlation))


def score():
    rows = load_train_validation(PROJECT, 'active')
    source = rows['train'].provenance['source_sha256']
    data = {split: soft_runner.prepared(r) for split, r in rows.items()}
    masks = {split: r.valid_mask for split, r in rows.items()}
    train_y = rows['train'].position_xy[masks['train']].astype(np.float64)
    train_d = rows['train'].direction[masks['train']]
    valid_y = rows['valid'].position_xy[masks['valid']].astype(np.float64)
    valid_d = rows['valid'].direction[masks['valid']]
    old = baseline()
    assert old['sources']['train']['source_sha256'] == source
    fit = {
        'cebra_time': verified_record(OUTPUT / 'cebra_time/manifest.json'),
        'soft_sampled_time': verified_record(OUTPUT / 'sampled/manifest.json'),
    }
    cebra, soft = fit['cebra_time'], fit['soft_sampled_time']
    assert cebra['config']['train_source_sha256'] == soft['train_source_sha256'] == source
    assert cebra['config']['steps'] == soft['steps'] == soft_runner.STEPS
    assert cebra['config']['time_offsets'] == soft['time_offset'] == TIME_OFFSET
    assert cebra['eligible_anchors'] == soft['eligible_train_anchors']
    cebra_10 = verified_record(cebra_runner.OUTPUT / 'cebra_time/manifest.json')
    soft_10 = verified_record(soft_runner.PILOT / 'sampled/manifest.json')
    assert cebra['init_sha256'] == cebra_10['init_sha256']
    assert soft['init_sha256'] == soft_10['init_sha256']
    cases = {name + '_10ms': dict(old['cases'][name], lag_ms=10,
        eligible_train_anchors=cebra_10['eligible_anchors']) for name in fit}

    evaluators = {}
    for name, record in fit.items():
        if name == 'cebra_time':
            model = cebra_runner.new_encoder().eval()
            checkpoint = OUTPUT / 'cebra_time/encoder.pt'
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        else:
            model = soft_trial_safe.make_model('transformer', 65, 4, soft_runner.DEVICE).eval()
            checkpoint = OUTPUT / 'sampled' / f'step_{soft_runner.STEPS:05d}.pt'
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')['model']
        model.load_state_dict(state)
        assert soft_runner.model_hash(model) == record['final_sha256']
        train_z = embed(model, rows['train'], data['train'], masks['train'])
        valid_z = embed(model, rows['valid'], data['valid'], masks['valid'])
        decoders = fit_decoders(train_z, train_y, valid_z, valid_y)
        label = name + '_100ms'
        evaluators[label] = model, decoders
        cases[label] = dict(step=soft_runner.STEPS, lag_ms=TIME_OFFSET,
            architecture=old['cases'][name]['architecture'],
            eligible_train_anchors=cebra['eligible_anchors'], training_seconds=record['active_seconds'],
            gpu_peak_allocated_mib=record['gpu_peak_allocated_bytes'] / 2**20,
            mean_distinct_encoded=record.get('mean_distinct_encoded'),
            checkpoint_sha256=sha256(checkpoint), decoder=decoders[2],
            validation=metrics(valid_y, valid_d, *predictions(decoders, valid_z, train_y, train_d)))

    # Freeze all decoder settings before opening the test split.
    rows['test'] = load_test_for_export(PROJECT, 'active')
    assert_disjoint(rows)
    masks['test'] = rows['test'].valid_mask
    data['test'] = soft_runner.prepared(rows['test'])
    support = {split: dict(trials=len(np.unique(r.trial_id)), windows=int(masks[split].sum()),
        sha256=hashlib.sha256(r.source_id[masks[split]].tobytes()).hexdigest()) for split, r in rows.items()}
    if support != old['support']:
        raise ValueError('The common decoder support changed')
    test_y = rows['test'].position_xy[masks['test']].astype(np.float64)
    test_d = rows['test'].direction[masks['test']]
    arrays = dict(test_position_xy=test_y, test_direction=test_d, test_source_id=rows['test'].source_id[masks['test']],
                  test_trial_id=rows['test'].trial_id[masks['test']], test_time_id=rows['test'].time_id[masks['test']])
    for label, (model, decoders) in evaluators.items():
        z = embed(model, rows['test'], data['test'], masks['test'])
        pred = predictions(decoders, z, train_y, train_d)
        cases[label]['test'] = metrics(test_y, test_d, *pred)
        arrays.update({label + suffix: values for suffix, values in zip(
            ('_embedding', '_ridge_xy', '_knn36_xy', '_knn36_direction'), (z, *pred))})
    np.savez_compressed(OUTPUT / 'heldout_predictions_100ms.npz', **arrays)
    source_paths = {split: r.provenance for split, r in rows.items()}
    autocorrelation = {str(lag): neural_autocorrelation(rows['train'].neural, rows['train'].trial_id, lag)
                       for lag in (10, TIME_OFFSET)}
    train = rows['train']
    common = np.flatnonzero(train.trial_id[:-TIME_OFFSET] == train.trial_id[TIME_OFFSET:])
    displacement = {str(lag): float(np.median(np.linalg.norm(
        train.position_xy[common + lag] - train.position_xy[common], axis=1))) for lag in (10, TIME_OFFSET)}
    same_direction = {str(lag): float(np.mean(train.direction[common + lag] == train.direction[common]))
                      for lag in (10, TIME_OFFSET)}
    atomic_json(OUTPUT / 'results.json', dict(cases=cases, support=support, seed=42, sources=source_paths,
        train_median_neural_autocorrelation_by_lag_ms=autocorrelation,
        common_train_anchors_median_displacement_cm=displacement,
        common_train_anchors_same_direction_fraction=same_direction,
        evaluation='strict interior [-5,+4]; kNN36 cosine TRAIN; Ridge TRAIN with alpha selected on VALID',
        lag_comparison='Same input and recipe; anchor eligibility depends on exact within-trial offset',
        baseline_scores=str(cebra_runner.OUTPUT / 'results.json')))
    table = OUTPUT / 'heldout_comparison.csv'
    order = ('cebra_time_10ms', 'cebra_time_100ms', 'soft_sampled_time_10ms', 'soft_sampled_time_100ms')
    write_csv(table, [dict(case=label, lag_ms=cases[label]['lag_ms'], architecture=cases[label]['architecture'],
        steps=cases[label]['step'], training_seconds=cases[label]['training_seconds'],
        mean_distinct_encoded=cases[label]['mean_distinct_encoded'],
        eligible_train_anchors=cases[label]['eligible_train_anchors'], **cases[label]['test']) for label in order])
    atomic_json(OUTPUT / 'verified_sha256.json', {name: sha256(OUTPUT / name) for name in
        ('results.json', 'heldout_comparison.csv', 'heldout_predictions_100ms.npz')})
    print(table.read_text(), flush=True)
    print('TRAIN neural lag autocorrelation:', autocorrelation, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with FileLock(str(OUTPUT / 'score.lock'), timeout=0):
        score()
