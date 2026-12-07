"""Fit the one approved Gaussian-logit Soft-Time comparison cell."""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from filelock import FileLock

from user_soft.loss import evaluate_soft
from user_soft.rat_runner import atomic_json, parameter_hash, sha256
from user_soft.time_gaussian_logits_loss import NAME, evaluate_gaussian_logits

from . import run_achilles_time_soft_2d as original
from . import run_time_soft as temporal
from . import soft_trial_safe as encoder


ROOT = original.ROOT
OUT = ROOT / 'results/parameter_optimization/soft_time_gaussian_logits/achilles/seed_42/fold_0'
REFERENCE = original.cell_directory(original.OUTPUT, 42, 0, 'time_soft', 'cnn')
SEED = 42
STEPS = 10000
DEVICE = original.DEVICE


def prepare_and_verify_reference():
    prepared, references = original.prepare_folds('achilles')
    splits = prepared[0]
    reference = json.loads((REFERENCE / 'decoding.json').read_text(encoding='utf-8'))
    original.read_completed_cell(REFERENCE)
    train = {key: value for key, value in splits['train'].items() if key != 'behavior'}
    checkpoint = encoder._read_checkpoint(REFERENCE / 'checkpoint.pt')
    config = reference['config']
    if checkpoint['step'] != STEPS or checkpoint['config'] != config:
        raise ValueError('The archived reference is incomplete or inconsistent')
    identity = {key: reference['row'][key] for key in ('rat', 'seed', 'fold')}
    if identity != {'rat': 'achilles', 'seed': SEED, 'fold': 0}:
        raise ValueError(f'Unexpected archived fit: {identity}')
    expected = dict(mode='time_soft', time_offset=10, time_sigma=2., architecture='cnn',
                    embedding_dim=3, encoder='offset10-model', hidden_units=32,
                    n_features=train['windows'].shape[-1], temperature=1., batch_size=512,
                    optimizer='Adam', learning_rate=3e-4, seed=SEED, device=str(DEVICE),
                    torch_version=str(torch.__version__), data_sha256=encoder._data_hash(train, {}))
    if config != expected or len(checkpoint['losses']) != STEPS:
        raise ValueError('Reference configuration or data differs from the requested comparison')
    for role, partition in splits.items():
        with np.load(REFERENCE / f'{role}_embedding.npz', allow_pickle=False) as arrays:
            for key in temporal.ROW_FIELDS:
                np.testing.assert_array_equal(arrays[key], partition[key].numpy())
    sampler = temporal.TimeSoftSampler(train['time_id'], train['trial_id'], 10, 2.)
    rng = torch.Generator(device='cpu').manual_seed(SEED)
    first_candidates, first_anchors = sampler.sample(512, rng)
    for _ in range(1, STEPS):
        sampler.sample(512, rng)
    if not torch.equal(rng.get_state(), checkpoint['batch_generator_rng']):
        raise ValueError('The full batch stream does not reproduce the archived sampler state')
    torch.manual_seed(SEED)
    initial = encoder.make_model('cnn', config['n_features'], 3, DEVICE)
    with torch.no_grad():
        z = encoder._encode(initial, train['windows'][first_candidates].to(DEVICE))
        batch = {key: train[key][first_candidates] for key in ('time_id', 'trial_id')}
        replay = evaluate_soft(z, batch, (), mode='time_soft', anchor_indices=first_anchors,
                               temperature=1., time_offset=10, time_sigma=2.)
    first_loss = float(replay.loss.cpu())
    np.testing.assert_allclose(first_loss, checkpoint['losses'][0], rtol=0., atol=2e-6)
    return splits, train, reference, dict(
        reference_manifest=REFERENCE.relative_to(ROOT).as_posix() + '/decoding.json',
        reference_manifest_sha256=sha256(REFERENCE / 'decoding.json'),
        reference_checkpoint_sha256=reference['artifacts']['checkpoint.pt'],
        reference_config=config, split_reference_sha256=references,
        reconstructed_initial_parameter_sha256=parameter_hash(initial),
        first_reference_loss_archived=checkpoint['losses'][0],
        first_reference_loss_recomputed=first_loss,
        sampler_final_rng_state_matches=True, train_valid_test_ids_match=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('The reference fit used CUDA in the cebra environment')
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / 'fit.lock', timeout=0):
        manifest_path = OUT / 'manifest.json'
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text(encoding='utf-8'))
            if not all(sha256(OUT / path) == digest for path, digest in saved['artifacts'].items()):
                raise ValueError('Previously completed variant artifacts have changed')
            print('The verified variant fit already exists', flush=True)
            return
        splits, train, reference, evidence = prepare_and_verify_reference()
        atomic_json(OUT / 'REFERENCE_VERIFICATION.json', evidence)
        print('Original fit verified: exact split, first training loss and final sampler RNG state', flush=True)
        checkpoint = OUT / 'checkpoint.pt'
        resume_step = encoder._read_checkpoint(checkpoint)['step'] if checkpoint.is_file() else 0
        torch.cuda.synchronize(DEVICE)
        started = time.perf_counter()
        model, config, losses, eligible = temporal.fit(
            train, steps=STEPS, batch_size=512, seed=SEED, device=DEVICE, time_offset=10,
            time_sigma=2., checkpoint_path=checkpoint, checkpoint_steps=original.CHECKPOINT_STEPS,
            loss_fn=evaluate_gaussian_logits, loss_name=NAME)
        torch.cuda.synchronize(DEVICE)
        train_seconds = time.perf_counter() - started
        saved = encoder._read_checkpoint(checkpoint)
        reference_state = encoder._read_checkpoint(REFERENCE / 'checkpoint.pt')
        if not torch.equal(saved['batch_generator_rng'], reference_state['batch_generator_rng']):
            raise ValueError('The new fit did not use the same batch stream')
        expected = dict(reference['config'], loss_variant=NAME)
        if config != expected or len(losses) != STEPS or not np.isfinite(losses).all():
            raise ValueError('Unexpected variant configuration or training trace')
        for role, partition in splits.items():
            temporal.export(model, partition, OUT / f'{role}_embedding.npz')
        original.write_csv(OUT / 'training_history.csv',
                           [dict(update=index, train_loss=loss) for index, loss in enumerate(losses, start=1)])
        files = [checkpoint, OUT / 'training_history.csv', OUT / 'REFERENCE_VERIFICATION.json',
                 *(OUT / f'{role}_embedding.npz' for role in splits),
                 *(OUT / 'checkpoints' / f'step_{step:05d}.pt' for step in original.CHECKPOINT_STEPS)]
        atomic_json(manifest_path, dict(
            status='complete', config=config, updates=STEPS, fold=0, eligible_train_anchors=eligible,
            resumed_from_step=resume_step, training_seconds_last_invocation=train_seconds,
            sampler_final_rng_state_matches_reference=True,
            artifacts={file.relative_to(OUT).as_posix(): sha256(file) for file in files}))
        print(f'Variant complete: {train_seconds:.1f} s of training in this invocation', flush=True)


if __name__ == '__main__':
    main()
