"""Compare CEBRA and sampled Soft on the same held-out monkey windows."""
from __future__ import annotations

import csv
import hashlib
import json

from filelock import FileLock
import numpy as np
import torch

from user_soft.data import assert_disjoint
from user_soft.monkey_data import load_test_for_export, load_train_validation
from user_soft.rat_runner import atomic_json
from . import run_time_soft, soft_trial_safe
from .prepare_data import PROJECT, sha256
from .run_monkey_heldout_cebra import CASES as CEBRA_CASES, OUTPUT, new_encoder
from .run_monkey_sampled_time_xy import CASE, exact_result as exact_mixed
from .run_monkey_time_sampling_pilot import DEVICE, PILOT, STEPS, model_hash, prepared
from .score_monkey_time_sampling_pilot import embed, fit_decoders, metrics, predictions, probes, read_fit


def verified_record(path):
    record = json.loads(path.read_text())
    if any(sha256(path.parent / name) != digest for name, digest in record['artifacts'].items()):
        raise ValueError(f'Artifact changed after fit: {path}')
    return record


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def mixed_probes(model, data, position, scales, batches):
    scores = [exact_mixed(model, data, position, scales, *batch) for batch in batches]
    ce = float(np.mean([float(score[0]) for score in scores]))
    entropy = float(np.mean([float(score[1]) for score in scores]))
    return dict(ce=ce, target_entropy=entropy, kl=ce - entropy)


def score():
    rows = load_train_validation(PROJECT, 'active')
    source = rows['train'].provenance['source_sha256']
    masks = {split: split_rows.valid_mask for split, split_rows in rows.items()}
    data = {split: prepared(split_rows) for split, split_rows in rows.items()}
    train_y = rows['train'].position_xy[masks['train']].astype(np.float64)
    train_d = rows['train'].direction[masks['train']]
    valid_y = rows['valid'].position_xy[masks['valid']].astype(np.float64)
    existing, history = read_fit('sampled')
    mixed = verified_record(OUTPUT / CASE / 'manifest.json')
    cebra = {key: verified_record(OUTPUT / key / 'manifest.json') for key in CEBRA_CASES}
    assert existing['steps'] == mixed['steps'] == STEPS
    assert existing['train_source_sha256'] == mixed['train_source_sha256'] == source
    assert existing['init_sha256'] == mixed['init_sha256']
    assert existing['final_batch_rng_sha256'] == mixed['final_batch_rng_sha256']
    assert all(record['config']['steps'] == STEPS and record['config']['train_source_sha256'] == source
               for record in cebra.values())
    assert cebra['cebra_time']['init_sha256'] == cebra['cebra_time_xy']['init_sha256']
    assert cebra['cebra_time_xy']['eligible_anchors'] == cebra['cebra_time']['eligible_anchors'] == existing['eligible_train_anchors']
    archive = json.loads((PILOT / 'results.json').read_text())
    probe_rng = torch.Generator().manual_seed(42002)
    sampler = run_time_soft.TimeSoftSampler(data['train']['time_id'], data['train']['trial_id'])
    batches = [sampler.sample(512, probe_rng) for _ in range(8)]
    position = torch.as_tensor(rows['train'].position_xy, dtype=torch.float32)

    evaluations, results = {}, {}
    for case, record, behavior in (
        ('cebra_time', cebra['cebra_time'], 'time'),
        ('cebra_time_xy', cebra['cebra_time_xy'], 'time_xy'),
        ('soft_sampled_time', existing, 'time'),
        (CASE, mixed, 'time_xy'),
    ):
        from_cebra = case in CEBRA_CASES
        if from_cebra:
            checkpoint = OUTPUT / case / 'encoder.pt'
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            model = new_encoder().eval()
        else:
            folder = OUTPUT / CASE if case == CASE else PILOT / 'sampled'
            checkpoint = folder / f'step_{STEPS:05d}.pt'
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')['model']
            model = soft_trial_safe.make_model('transformer', 65, 4, DEVICE).eval()
        model.load_state_dict(state)
        assert model_hash(model) == record['final_sha256']
        train_z = embed(model, rows['train'], data['train'], masks['train'])
        valid_z = embed(model, rows['valid'], data['valid'], masks['valid'])
        decoders = fit_decoders(train_z, train_y, valid_z, valid_y)
        valid_pred = predictions(decoders, valid_z, train_y, train_d)
        results[case] = dict(step=STEPS, architecture='CNN Offset10' if from_cebra else 'Transformer',
            behavior=behavior, training_seconds=record['active_seconds'],
            gpu_peak_allocated_mib=record['gpu_peak_allocated_bytes'] / 2**20,
            mean_distinct_encoded=record.get('mean_distinct_encoded'),
            window_occurrences_per_update=(3072 if behavior == 'time_xy' else 1536) if from_cebra else None,
            first100_training_loss=(float(np.mean([float(r['training_loss']) for r in history[:100]]))
                if case == 'soft_sampled_time' else record['first100_loss']),
            final100_training_loss=record['final100_loss'], checkpoint_sha256=sha256(checkpoint),
            decoder=decoders[2], validation=metrics(valid_y, rows['valid'].direction[masks['valid']], *valid_pred))
        if not from_cebra:
            time_probe = probes(model, data['train'], batches)
            results[case]['soft_exact_probe_time'] = dict(ce=time_probe['probe_exact_ce_mean'],
                target_entropy=time_probe['probe_target_entropy_mean'], kl=time_probe['probe_exact_kl_mean'])
            results[case]['soft_exact_probe_time_xy'] = mixed_probes(model, data['train'], position, mixed['scales'], batches)
        evaluations[case] = model, decoders

    # TEST is opened only after all four decoder settings are fixed.
    rows['test'] = load_test_for_export(PROJECT, 'active')
    assert_disjoint(rows)
    masks['test'] = rows['test'].valid_mask
    data['test'] = prepared(rows['test'])
    test_y = rows['test'].position_xy[masks['test']].astype(np.float64)
    test_d = rows['test'].direction[masks['test']]
    support = {split: dict(trials=len(np.unique(r.trial_id)), windows=int(masks[split].sum()),
        sha256=hashlib.sha256(r.source_id[masks[split]].tobytes()).hexdigest()) for split, r in rows.items()}
    if support != archive['support']:
        raise ValueError('Decoding support differs from the existing Soft pilot')
    arrays = dict(test_position_xy=test_y, test_direction=test_d, test_source_id=rows['test'].source_id[masks['test']],
                  test_trial_id=rows['test'].trial_id[masks['test']], test_time_id=rows['test'].time_id[masks['test']])
    for case, (model, decoders) in evaluations.items():
        test_z = embed(model, rows['test'], data['test'], masks['test'])
        pred = predictions(decoders, test_z, train_y, train_d)
        results[case]['test'] = metrics(test_y, test_d, *pred)
        arrays.update({case + suffix: values for suffix, values in zip(
            ('_embedding', '_ridge_xy', '_knn36_xy', '_knn36_direction'), (test_z, *pred))})
    old_test = archive['cases']['sampled_10000']['test']
    for name, value in old_test.items():
        np.testing.assert_allclose(results['soft_sampled_time']['test'][name], value, rtol=1e-6, atol=1e-7)
    np.savez_compressed(OUTPUT / 'heldout_predictions.npz', **arrays)
    atomic_json(OUTPUT / 'results.json', dict(cases=results, support=support, seed=42,
        sources={split: r.provenance for split, r in rows.items()},
        evaluation='strict interior [-5,+4]; kNN36 cosine TRAIN; Ridge TRAIN with alpha selected on VALID',
        loss_note='The CEBRA InfoNCE and estimated Soft CE have different definitions and scales.',
        runtime_note='CEBRA fit wall time includes estimator initialization; Soft sums active update times.',
        sample_time_replay_verified=True, device=torch.cuda.get_device_name(DEVICE)))
    csv_rows = [dict(case=case, architecture=r['architecture'], steps=r['step'],
        training_seconds=r['training_seconds'], mean_distinct_encoded=r['mean_distinct_encoded'],
        gpu_peak_allocated_mib=r['gpu_peak_allocated_mib'], **r['test']) for case, r in results.items()]
    table = OUTPUT / 'heldout_comparison.csv'
    write_csv(table, csv_rows)
    atomic_json(OUTPUT / 'verified_sha256.json', {name: sha256(OUTPUT / name) for name in
        ('results.json', 'heldout_comparison.csv', 'heldout_predictions.npz')})
    print(table.read_text(), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with FileLock(str(OUTPUT / 'score.lock'), timeout=0):
        score()
