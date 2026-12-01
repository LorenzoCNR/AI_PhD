"""Compare Transformer context lengths 10, 20 and 40 for reduced Soft Time."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock

from user_soft.data import load_official_splits, sha256
from user_soft.rat_runner import atomic_json, now
from user_soft.transformer_runner import TransformerInputAdapter, frozen_config

from . import run_achilles_reduced_sampling as shared
from .cebra_trial_safe import trial_bounds


BASELINE = shared.OUTPUT
OUTPUT = BASELINE.parent / 'transformer_context_10_20_40'
SEED, DELTA = 42, 10
BASE_CONTEXT, LARGEST_CONTEXT = 10, 40
MODE, ARCH = 'time_soft', 'transformer'


class VariableContextTransformer(TransformerInputAdapter):
    def __init__(self, n_features, config, context):
        super().__init__(n_features, config)
        self.context = context

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.context:
            raise ValueError(f'Expected Transformer input [B, N, {self.context}]')
        return self.encoder(x.transpose(1, 2))


def contexts(original, n_bins):
    result, counts = {}, {}
    for fold, prepared in original.items():
        rows = load_official_splits(shared.ROOT, 'achilles', fold)
        result[fold], counts[fold] = {}, {}
        for split, data in prepared.items():
            trial_ids = data['trial_id'].numpy()
            np.testing.assert_array_equal(data['source_id'].numpy(), rows[split].source_id)
            first, last = trial_bounds(trial_ids, len(trial_ids))
            if np.min(last-first+1) < n_bins:
                raise ValueError(f'Trial too short for {n_bins} bins on fold {fold}/{split}')
            centers = np.arange(len(trial_ids))
            half = n_bins // 2
            clamped = np.maximum(np.minimum(centers, last-half+1), first+half)
            indices = clamped[:, None] + np.arange(-half, n_bins-half)
            if np.any(trial_ids[indices] != trial_ids[:, None]):
                raise AssertionError(f'Cross-trial context at fold {fold}/{split}')
            windows = torch.as_tensor(rows[split].neural)[torch.from_numpy(indices)]
            result[fold][split] = dict(data, windows=windows)
            counts[fold][split] = dict(rows=len(centers), strictly_centered=int((centers==clamped).sum()),
                                       distinct_windows=int(np.unique(indices[:, 0]).size))
            if n_bins == BASE_CONTEXT:
                torch.testing.assert_close(windows, data['windows'], rtol=0, atol=0)
    return result, counts


def strict_support(data):
    half = LARGEST_CONTEXT // 2
    first, last = trial_bounds(data['trial_id'].numpy(), len(data['trial_id']))
    index = np.arange(len(first))
    return (index >= first+half) & (index <= last-half+1)


def trained_path(root, fold):
    return root / 'fits' / f'seed_{SEED}' / MODE / ARCH / f'delta_{DELTA}' / f'fold_{fold}'


def score_on_common_interior(folder, prepared):
    embeddings, interior = {}, {}
    for split, data in prepared.items():
        keep = strict_support(data)
        with np.load(folder / f'{split}_embedding.npz', allow_pickle=False) as a:
            np.testing.assert_array_equal(a['source_id'], data['source_id'].numpy())
            embeddings[split] = a['embedding_unit'][keep]
        interior[split] = {'behavior': data['behavior'][keep]}
    return shared.score(embeddings, interior)


def reference(model, prepared, batches, mode, arch, seed, fold, scales):
    folder = trained_path(BASELINE, fold)
    result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    with (folder/'exact_loss.csv').open(newline='', encoding='utf-8') as stream:
        curves = [dict(row, arm='standard') for row in csv.DictReader(stream) if row['arm']=='reduced']
    with (folder/'sampled_training.csv').open(newline='', encoding='utf-8') as stream:
        training = [float(row['train_loss']) for row in csv.DictReader(stream)]
    metrics = dict(result['reduced'], train_seconds=result['reduced_seconds'], timing_definition='10-bin sampled fit')
    return metrics, curves, training


def record(folder, prepared, n_bins, fold):
    result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    scores = score_on_common_interior(folder, prepared)
    return dict(context_bins=n_bins, context_ms=25*n_bins, fold=fold,
                train_seconds=result['reduced_seconds'], ms_per_update=1000*result['reduced_seconds']/shared.STEPS,
                peak_gpu_mib=result['peak_gpu_bytes']/(1024**2), mean_encoded_windows=result['encoded_windows'],
                **{m:result['reduced'][m] for m in shared.METRICS},
                **{f'interior_{m}':scores[m] for m in shared.METRICS})


def summarize(rows):
    shared.original.write_csv(OUTPUT/'fold_comparison.csv', rows)
    aggregated = []
    for n_bins in (10, 20, 40):
        group = [row for row in rows if row['context_bins']==n_bins]
        if len(group)==len(shared.FOLDS):
            aggregated.append(dict(context_bins=n_bins, n_folds=len(group),
                **{key:float(np.mean([row[key] for row in group])) for key in group[0]
                   if key not in ('context_bins','fold')}))
    shared.original.write_csv(OUTPUT/'comparison.csv', aggregated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='Check data support and encoder shape without fitting')
    args = parser.parse_args()
    torch.set_num_threads(2)
    original, source_hashes = shared.prepare()
    configurations, counts = {}, {}
    for n_bins in (10, 20, 40):
        configurations[n_bins], counts[n_bins] = contexts(original, n_bins)
        if args.preflight:
            config = frozen_config('achilles', 0, SEED, 'soft_v1_stable')
            config['output_dimension'] = 3
            inputs = configurations[n_bins][0]['train']['windows'][:2]
            model = VariableContextTransformer(inputs.shape[-1], config, n_bins).eval()
            with torch.no_grad():
                z = model(inputs.transpose(1, 2))
            if z.shape != (2, 3) or not torch.isfinite(z).all():
                raise ValueError(f'Invalid expected 3D output at {n_bins} bins')
            print(f'{n_bins} bins: train supports {[counts[n_bins][f]["train"] for f in shared.FOLDS]}', flush=True)
    if args.preflight:
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT/'campaign.lock', timeout=0):
        atomic_json(OUTPUT/'manifest.json', dict(seed=SEED, delta=DELTA, sigma=2, context_bins=[10,20,40],
            folds=list(shared.FOLDS), updates=shared.STEPS, architecture=ARCH, condition=MODE,
            anchor_batch=512, shared_candidates=512, input='trial-clamped; same row and label IDs at all lengths',
            interior='kNN fit and evaluate on common strictly centered 40-bin rows in each split', supports=counts,
            input_references=source_hashes, script_sha256=sha256(__file__), engine_sha256=sha256(shared.__file__)))
        state = dict(status='running', pid=os.getpid(), completed=0, total=6, current=None, updated=now())
        state_path = OUTPUT/'campaign_state.json'
        atomic_json(state_path, state)
        try:
            rows = [record(trained_path(BASELINE, fold), original[fold], 10, fold) for fold in shared.FOLDS]
            summarize(rows)
            for n_bins in (20, 40):
                def make_model(architecture, n_features, embedding_dim, device):
                    if architecture != ARCH:
                        raise ValueError('This pilot uses only Transformer')
                    config = frozen_config('achilles', 0, SEED, 'soft_v1_stable')
                    config['output_dimension'] = embedding_dim
                    return VariableContextTransformer(n_features, config, n_bins).to(device)

                for fold in shared.FOLDS:
                    state.update(current=dict(context_bins=n_bins, fold=fold), updated=now())
                    atomic_json(state_path, state)
                    print(f'START context={n_bins} fold={fold}', flush=True)
                    folder = OUTPUT / f'context_{n_bins}'
                    prepared = configurations[n_bins][fold]
                    with patch.multiple(shared, OUTPUT=folder, standard_result=reference), \
                            patch.object(shared.encoder, 'make_model', make_model):
                        shared.train_cell(prepared, SEED, fold, MODE, ARCH, DELTA, shared.STEPS)
                    rows.append(record(trained_path(folder, fold), prepared, n_bins, fold))
                    summarize(rows)
                    state.update(completed=len(rows)-3, updated=now())
                    atomic_json(state_path, state)
                    print(f'COMPLETE context={n_bins} fold={fold}', flush=True)
        except BaseException as error:
            atomic_json(state_path, dict(state, status='failed', error=repr(error), updated=now()))
            raise
        atomic_json(state_path, dict(state, status='complete', current=None, updated=now()))


if __name__ == '__main__':
    main()
