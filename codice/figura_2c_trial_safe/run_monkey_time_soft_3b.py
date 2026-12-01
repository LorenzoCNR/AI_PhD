"""Fit the two 4D Soft-Time encoders for the descriptive monkey Figure 3B."""
from __future__ import annotations

import json
import os
import time

from filelock import FileLock
import joblib
import numpy as np
import torch

from user_soft.rat_runner import atomic_json, now

from . import run_time_soft
from .prepare_data import PROJECT, sha256
from .run_achilles_time_soft_2d import write_csv


SOURCE = PROJECT / 'data/monkey_reaching_preload_smth_40/active_all.jl'
SPLITS = PROJECT / 'results/monkey_figure3_v1/stage00_data/DATA_AND_SPLIT_PROVENANCE.json'
REFERENCE = (PROJECT / 'results/monkey_figure3_paper_v1/stage02_embedding'
             / 'figure3b_active_time_4d/seed_42')
OUTPUT = PROJECT / 'results/figura_3/b/stime/soft_time'
ARCHITECTURES = ('cnn', 'transformer')
MILESTONES = (500, 1000, 2000, 5000, 10000)


def prepare():
    split_record = json.loads(SPLITS.read_text(encoding='utf-8'))
    source_digest = sha256(SOURCE)
    if source_digest != split_record['source_file_hashes'][SOURCE.name]['sha256']:
        raise ValueError('Active full-recording source hash mismatch')
    data = joblib.load(SOURCE)
    length, count = int(data['trial_len']), int(data['num_trials'])
    neural = np.asarray(data['spikes'], dtype=np.float32)
    if (length, count, neural.shape) != (600, 193, (115800, 65)) or not np.isfinite(neural).all():
        raise ValueError('Unexpected neural dimensions or values')
    trial_ids = np.asarray(split_record['session_trial_indices_by_split']['active']['all'], dtype=np.int64)
    if trial_ids.shape != (count,) or len(np.unique(trial_ids)) != count or np.any(data['passive']):
        raise ValueError('Invalid active trials')
    trial_id = np.repeat(trial_ids, length)
    time_id = np.tile(np.arange(length, dtype=np.int64), count)
    direction = np.repeat(np.asarray(data['movement_dir']), length)
    if not np.array_equal(np.unique(direction), np.arange(8)):
        raise ValueError('Expected 8 target directions for the plot metadata')
    position = np.asarray(data['pos'], dtype=np.float32)
    ref_record = json.loads((REFERENCE / 'EMBEDDING_PROVENANCE.json').read_text(encoding='utf-8'))
    reference_path = REFERENCE / 'all_trials.npz'
    if (sha256(reference_path) != ref_record['embedding_sha256']
            or ref_record['source_sha256'] != source_digest):
        raise ValueError('CEBRA-Time 3B reference or source hash mismatch')
    with np.load(reference_path, allow_pickle=False) as reference:
        for key, values in dict(neural=neural, trial_id=trial_id, time_id=time_id,
                                direction=direction, position_xy=position).items():
            np.testing.assert_array_equal(values, reference[key], err_msg=key)
    trial_safe = run_time_soft.prepare_windows(dict(neural=neural, trial_id=trial_id,
        time_id=time_id, source_id=trial_id * length + time_id))
    return trial_safe, dict(direction=direction.astype(np.int64), position_xy=position), source_digest


def run_fit(architecture, prepared, metadata, source_digest):
    folder = OUTPUT / architecture / 'seed_42'
    manifest = folder / 'manifest.json'
    if manifest.is_file():
        record = json.loads(manifest.read_text(encoding='utf-8'))
        if (record['source_sha256'] != source_digest or any(sha256(folder / name) != digest
                   for name, digest in record['artifacts'].items())):
            raise ValueError(f'Completed fit changed: {folder}')
        print(f'REUSE {architecture}', flush=True)
        return
    checkpoint = folder / 'checkpoint.pt'
    print(f'START {architecture} — 10000 updates, seed 42, output 4D', flush=True)
    started = time.perf_counter()
    model, config, losses, eligible = run_time_soft.fit(prepared, steps=10000, batch_size=512, seed=42,
        architecture=architecture, embedding_dim=4, checkpoint_path=checkpoint, device='cuda:0',
        scope='full', checkpoint_steps=MILESTONES, time_offset=10, time_sigma=2.)
    fit_seconds = time.perf_counter() - started
    if eligible != 193 * 590 or len(losses) != 10000 or not np.isfinite(losses).all():
        raise ValueError(f'Invalid training history or eligible anchor count: {architecture}')
    embedding = folder / 'full_embedding.npz'
    run_time_soft.export(model, prepared, embedding, metadata=metadata)
    with np.load(embedding, allow_pickle=False) as archive:
        z = archive['embedding_unit']
        if z.shape != (115800, 4) or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-6):
            raise ValueError(f'Invalid embedding dimensions or norms: {architecture}')
        for key in run_time_soft.ROW_FIELDS:
            np.testing.assert_array_equal(archive[key], prepared[key].numpy())
        for key, array in metadata.items():
            np.testing.assert_array_equal(archive[key], array)
    history = folder / 'training_history.csv'
    write_csv(history, [dict(update=i, train_loss=loss) for i, loss in enumerate(losses, 1)])
    files = [checkpoint, embedding, history, *(folder / 'checkpoints' / f'step_{i:05}.pt' for i in MILESTONES)]
    atomic_json(manifest, dict(figure='3b', population='active', scope='full_recording_descriptive',
        held_out=False, config=config, updates=len(losses), trials=193, train_rows=115800, bin_ms=1,
        input_windows='10 bins shifted inside each trial at edges, no cross-trial neural context',
        behavior='direction and position exported for plotting only', eligible_train_anchors=eligible,
        fit_seconds=fit_seconds, source=SOURCE.relative_to(PROJECT).as_posix(), source_sha256=source_digest,
        split_provenance_sha256=sha256(SPLITS), cebra_time_reference_sha256=sha256(REFERENCE / 'all_trials.npz'),
        artifacts={file.relative_to(folder).as_posix(): sha256(file) for file in files}))
    print(f'COMPLETE {architecture} — {fit_seconds:.1f}s training, 115800 x 4', flush=True)


def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the Figure 3B fits')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / 'campaign.lock', timeout=0):
        state_file = OUTPUT / 'campaign_state.json'
        state = dict(status='preparing', pid=os.getpid(), started=now(), completed=[], current=None)
        atomic_json(state_file, state)
        try:
            prepared, metadata, source_digest = prepare()
            for architecture in ARCHITECTURES:
                state.update(status='running', current=architecture, updated=now())
                atomic_json(state_file, state)
                run_fit(architecture, prepared, metadata, source_digest)
                state['completed'].append(architecture)
                torch.cuda.empty_cache()
        except Exception as error:
            atomic_json(state_file, dict(state, status='failed', error=str(error), updated=now()))
            raise
        atomic_json(state_file, dict(state, status='complete', current=None, updated=now()))


if __name__ == '__main__':
    main()
