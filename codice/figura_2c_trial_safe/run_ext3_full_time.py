"""Complete the full-recording, full-sampling Soft Time fits for Extended Data 3."""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import torch
from filelock import FileLock

from user_soft.full_recording_runner import load_full_recording
from user_soft.rat_runner import atomic_json, now

from . import run_time_soft as temporal


ROOT = temporal.TIME_SOFT_RESULTS
CAMPAIGN = ROOT / 'ext3_full_time'
RATS = ('buddy', 'cicero', 'gatsby')
ARCHITECTURES = ('cnn', 'transformer')
UPDATES = 10000
SEED = 42


def verify_fit(folder, rat, architecture, reference, rows):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    config = manifest['config']
    if (manifest['rat'] != rat or manifest['scope'] != 'full'
            or manifest['updates'] != UPDATES or manifest['train_rows'] != len(rows['source_id'])
            or config['architecture'] != architecture
            or any(config[key] != value for key, value in reference.items()
                   if key not in ('n_features', 'data_sha256', 'torch_version'))):
        raise ValueError(f'Fit configuration differs from the Achilles baseline: {folder}')
    for path, digest in manifest['artifacts'].items():
        if temporal.sha256(folder / path) != digest:
            raise ValueError(f'Artifact checksum mismatch: {folder / path}')
    with np.load(folder / 'full_embedding.npz', allow_pickle=False) as arrays:
        for field in temporal.ROW_FIELDS:
            np.testing.assert_array_equal(arrays[field], rows[field])
        embedding = arrays['embedding_unit']
        if embedding.shape != (len(rows['source_id']), 3) or not np.isfinite(embedding).all():
            raise ValueError(f'Invalid embeddings: {folder}')
        np.testing.assert_allclose(np.linalg.norm(embedding, axis=1), 1., atol=2e-6)
    return manifest


def fit(rat, architecture, rows, prepared, source_path, reference):
    folder = ROOT / rat / f'full_{architecture}_seed_{SEED}'
    if (folder / 'manifest.json').exists():
        return verify_fit(folder, rat, architecture, reference, rows)

    started = time.perf_counter()
    checkpoint = folder / 'checkpoint.pt'
    model, config, losses, eligible = temporal.fit(
        prepared, steps=UPDATES, batch_size=reference['batch_size'], seed=SEED,
        device='cuda:0', time_offset=reference['time_offset'], time_sigma=reference['time_sigma'],
        checkpoint_path=checkpoint, architecture=architecture, mode='time_soft',
        scope='full', embedding_dim=reference['embedding_dim'])
    if not np.isfinite(losses).all():
        raise FloatingPointError(f'Non-finite training loss: {folder}')
    embedding = folder / 'full_embedding.npz'
    temporal.export(model, prepared, embedding)
    history = folder / 'training_history.csv'
    temporary = history.with_suffix('.partial.csv')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('update', 'train_loss'))
        writer.writerows(enumerate(losses, start=1))
    temporary.replace(history)
    atomic_json(folder / 'manifest.json', dict(
        rat=rat, scope='full', fold=None, training_split='full',
        config=config, updates=UPDATES, train_rows=len(rows['source_id']),
        eligible_train_anchors=eligible, source_sha256=temporal.sha256(source_path),
        sampler='Full candidate union from trial-safe Gaussian temporal neighborhoods',
        training_and_export_seconds=time.perf_counter() - started,
        artifacts={p.name: temporal.sha256(p) for p in (checkpoint, history, embedding)}))
    return verify_fit(folder, rat, architecture, reference, rows)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('The Ext3 campaign requires CUDA in the cebra environment')
    torch.set_num_threads(2)
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    with FileLock(CAMPAIGN / 'campaign.lock', timeout=0):
        state_path = CAMPAIGN / 'campaign_state.json'
        state = dict(status='running', pid=os.getpid(), total=6, completed=[], current=None)
        try:
            for rat in RATS:
                recording, source_path = load_full_recording(rat)
                rows = {key: getattr(recording, key) for key in ('neural', *temporal.ROW_FIELDS)}
                prepared = temporal.prepare_windows(rows)
                for architecture in ARCHITECTURES:
                    reference_path = ROOT / 'achilles' / f'full_{architecture}_seed_{SEED}' / 'manifest.json'
                    reference = json.loads(reference_path.read_text(encoding='utf-8'))['config']
                    state.update(current=f'{rat}/{architecture}', updated=now())
                    atomic_json(state_path, state)
                    print(f"{state['current']}: {len(rows['source_id'])} rows, {UPDATES} updates", flush=True)
                    manifest = fit(rat, architecture, rows, prepared, source_path, reference)
                    state['completed'].append(state['current'])
                    atomic_json(state_path, dict(state, updated=now()))
                    print(f"{state['current']}: verified ({manifest.get('training_and_export_seconds', 0):.1f} s)", flush=True)
            state.update(status='complete', current=None)
        except BaseException as error:
            state.update(status='failed', error=repr(error))
            raise
        finally:
            atomic_json(state_path, dict(state, updated=now()))


if __name__ == '__main__':
    main()
