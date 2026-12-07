"""Run the Achilles Figure 2D temporal Soft campaign in seed/model/fold order."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from cebra_replica.rat_rebuild_1e_ed4_metrics_10seed import decode
from user_soft.data import load_official_splits, sha256
from user_soft.rat_runner import atomic_json, now

from . import run_time_soft


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/figura_2/fig2d/output/metriche/time_soft_10seed/run_001'
REFERENCE = (ROOT / 'results/rat_paper_fig1e_ed4_10seed_v2/soft_embedding_exports_v1'
             / 'direction_position/cnn/stage02_embedding/achilles')
SEEDS = range(42, 52)
FOLDS = range(3)
MODELS = (
    ('time_soft', 'cnn', 'Soft CNN Time'),
    ('time_soft', 'transformer', 'Soft Transformer Time'),
    ('time_behavior_soft', 'cnn', 'Soft CNN Time + Position + Direction'),
    ('time_behavior_soft', 'transformer', 'Soft Transformer Time + Position + Direction'),
)
CHECKPOINT_STEPS = (500, 1000, 2000, 5000, 10000)
METRICS = ('test_total_r2', 'test_position_error_m')
DEVICE = torch.device('cuda:0')


def prepare_folds(rat='achilles'):
    """Check exact dataset support against the existing local Figure 2D baseline."""
    folds, references = {}, {}
    for fold in FOLDS:
        rows = load_official_splits(ROOT, rat, fold)
        prepared = {}
        for split, data in rows.items():
            reference = REFERENCE.parent / rat / f'fold_{fold}/soft_v1_stable/seed_42/{split}_embedding.npz'
            with np.load(reference, allow_pickle=False) as baseline:
                np.testing.assert_array_equal(data.source_id, baseline['source_id'])
                np.testing.assert_array_equal(data.behavior, baseline['behavior'])
            references[reference.relative_to(ROOT).as_posix()] = sha256(reference)
            prepared[split] = run_time_soft.prepare_windows(
                {key: getattr(data, key) for key in ('neural', 'behavior', *run_time_soft.ROW_FIELDS)})
        folds[fold] = prepared
    return folds, references


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix('.partial.csv')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_scores(rows):
    write_csv(OUTPUT / 'heldout_decoding.csv', rows)
    seed_points = []
    for seed in SEEDS:
        for _, _, method in MODELS:
            values = [row for row in rows if row['seed'] == seed and row['method'] == method]
            if {row['fold'] for row in values} == set(FOLDS):
                seed_points.append(dict(rat='achilles', method=method, seed=seed, n_folds=len(values),
                    **{key: float(np.mean([row[key] for row in values])) for key in METRICS}))
    write_csv(OUTPUT / 'decoding_seed_means.csv', seed_points)
    summaries = []
    for _, _, method in MODELS:
        values = [row for row in seed_points if row['method'] == method]
        if values:
            summaries.append(dict(rat='achilles', method=method, n_completed_seeds=len(values),
                **{f'{key}_median': float(np.median([row[key] for row in values])) for key in METRICS}))
    write_csv(OUTPUT / 'decoding_summary.csv', summaries)


def cell_directory(output, seed, fold, mode, architecture):
    return output / 'fits' / f'seed_{seed}' / mode / architecture / f'fold_{fold}'


def read_completed_cell(directory):
    saved = json.loads((directory / 'decoding.json').read_text(encoding='utf-8'))
    for name, digest in saved['artifacts'].items():
        if sha256(directory / name) != digest:
            raise RuntimeError(f'Artifact changed: {directory / name}')
    return saved['row']


def run_cell(prepared, seed, fold, mode, architecture, method, *, rat='achilles', output=OUTPUT):
    directory = cell_directory(output, seed, fold, mode, architecture)
    path = directory / 'decoding.json'
    if path.is_file():
        return read_completed_cell(directory)

    train = prepared['train']
    if mode == 'time_soft':
        train = {key: value for key, value in train.items() if key != 'behavior'}
    model, config, losses, eligible = run_time_soft.fit(
        train, steps=10000, batch_size=512, seed=seed, device=DEVICE,
        time_offset=10, time_sigma=2., checkpoint_path=directory / 'checkpoint.pt',
        architecture=architecture, mode=mode, metadata_temperature=.5,
        scope='split', checkpoint_steps=CHECKPOINT_STEPS)

    data = {}
    embeddings = []
    for split, inputs in prepared.items():
        export = directory / f'{split}_embedding.npz'
        run_time_soft.export(model, inputs, export)
        with np.load(export, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['source_id'], inputs['source_id'].numpy())
            data[split] = archive['embedding_unit'], inputs['behavior'].numpy()
        embeddings.append(export)
    k, score, r2, error = decode(*(data[split] for split in ('train', 'valid', 'test')), device=DEVICE)
    row = dict(method=method, rat=rat, fold=fold, seed=seed, selected_k=k,
               validation_total_r2=score, test_total_r2=r2, test_position_error_m=error,
               **{f'{split}_rows': len(inputs['source_id']) for split, inputs in prepared.items()})
    history = directory / 'training_history.csv'
    write_csv(history, [dict(update=update, train_loss=value) for update, value in enumerate(losses, 1)])
    artifacts = [directory / 'checkpoint.pt', history, *embeddings,
                 *(directory / 'checkpoints' / f'step_{step:05}.pt' for step in CHECKPOINT_STEPS)]
    atomic_json(path, dict(row=row, config=config, eligible_train_anchors=eligible,
                           artifacts={file.relative_to(directory).as_posix(): sha256(file) for file in artifacts}))
    return row


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / 'campaign.lock', timeout=0):
        folds, references = prepare_folds()
        schedule = [(seed, mode, architecture, method, fold) for seed in SEEDS
                    for mode, architecture, method in MODELS for fold in FOLDS]
        manifest_path = OUTPUT / 'campaign_manifest.json'
        manifest = dict(rat='achilles', seeds=list(SEEDS), folds=list(FOLDS), models=[list(m) for m in MODELS],
                        n_fits=len(schedule), updates=10000, batch_size=512, checkpoint_steps=list(CHECKPOINT_STEPS),
                        temperature=1., metadata_temperature=.5, time_offset=10, time_sigma=2.,
                        reference_sha256=references,
                        decoder='same held-out cosine kNN as the existing Figure 2D',
                        units={'test_total_r2':'fraction','test_position_error_m':'m'})
        if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('Campaign settings or baseline inputs changed')
        atomic_json(manifest_path, manifest)

        state_path = OUTPUT / 'campaign_state.json'
        rows = []
        state = dict(status='running', pid=os.getpid(), total=len(schedule), completed=0, started=now())
        try:
            for seed, mode, architecture, method, fold in schedule:
                state.update(current=dict(seed=seed, method=method, fold=fold), updated=now())
                atomic_json(state_path, state)
                print(f'START {len(rows)+1}/{len(schedule)} seed={seed} {method} fold={fold}', flush=True)
                rows.append(run_cell(folds[fold], seed, fold, mode, architecture, method))
                write_scores(rows)
                state.update(completed=len(rows), updated=now())
                atomic_json(state_path, state)
                print(f'COMPLETE {len(rows)}/{len(schedule)} seed={seed} {method} fold={fold}', flush=True)
        except Exception as error:
            atomic_json(state_path, dict(state, status='failed', error=str(error), updated=now()))
            raise
        atomic_json(state_path, dict(state, status='complete', current=None, updated=now()))


if __name__ == '__main__':
    main()
