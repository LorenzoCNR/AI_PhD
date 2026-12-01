"""Complete the Achilles Transformer context comparison with exact full sampling."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock
from torch.utils.checkpoint import checkpoint

from user_soft.data import sha256
from user_soft.rat_runner import atomic_json, now
from user_soft.transformer_runner import frozen_config

from . import run_achilles_context_pilot as context
from . import run_achilles_reduced_sampling as shared


OUTPUT = context.OUTPUT / 'full_sampling'


class CheckpointedTransformer(context.VariableContextTransformer):
    def forward(self, x):
        encode = super().forward
        if self.training and torch.is_grad_enabled():
            return torch.cat([checkpoint(encode, part, use_reentrant=False) for part in x.split(256)])
        return encode(x)


def full_update(model, data, batch, mode, delta, scale, rng):
    if mode != context.MODE or scale is not None:
        raise ValueError('This exact update is only for Soft Time')
    result = shared.exact(model, data, batch, mode, delta, scales=None)
    n_windows = len(batch[0])
    return result.loss, n_windows, n_windows


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def sample_reference(n_bins):
    def read_reference(model, prepared, batches, mode, arch, seed, fold, scales):
        folder = context.trained_path(context.OUTPUT / f'context_{n_bins}', fold)
        result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
        curves = [dict(row, arm='standard') for row in read_csv(folder/'exact_loss.csv') if row['arm']=='reduced']
        history = [float(row['train_loss']) for row in read_csv(folder/'sampled_training.csv')]
        scores = dict(result['reduced'], train_seconds=result['reduced_seconds'], timing_definition='sampled fit')
        return scores, curves, history

    return read_reference


def train_full(prepared, n_bins, fold):
    destination = OUTPUT / f'context_{n_bins}'
    folder = context.trained_path(destination, fold)
    folder.mkdir(parents=True, exist_ok=True)
    policy_path = folder/'memory_policy.json'
    policy = (json.loads(policy_path.read_text(encoding='utf-8'))['policy']
              if policy_path.is_file() else 'regular')

    def fit(policy):
        def make_model(architecture, n_features, embedding_dim, device):
            if architecture != context.ARCH:
                raise ValueError('This pilot uses only Transformer')
            config = frozen_config('achilles', fold, context.SEED, 'soft_v1_stable')
            config['output_dimension'] = embedding_dim
            factory = CheckpointedTransformer if policy=='gradient_checkpointing' else context.VariableContextTransformer
            return factory(n_features, config, n_bins).to(device)

        atomic_json(policy_path, dict(policy=policy))
        with patch.multiple(shared, OUTPUT=destination, reduced=full_update, standard_result=sample_reference(n_bins)), \
                patch.object(shared.encoder, 'make_model', make_model):
            shared.train_cell(prepared, context.SEED, fold, context.MODE, context.ARCH, context.DELTA, shared.STEPS)

    try:
        fit(policy)
    except torch.cuda.OutOfMemoryError:
        if policy == 'gradient_checkpointing':
            raise
        policy = 'gradient_checkpointing'
        print(f'RETRY context={n_bins} fold={fold}: gradient checkpointing', flush=True)
    else:
        return folder, policy
    gc.collect()
    torch.cuda.empty_cache()
    fit(policy)
    return folder, policy


def baseline_full(original):
    rows = []
    for fold, prepared in original.items():
        folder = shared.original.OUTPUT / 'fits' / f'seed_{context.SEED}' / context.MODE / context.ARCH / f'fold_{fold}'
        result = json.loads((context.trained_path(context.BASELINE, fold)/'result.json').read_text(encoding='utf-8'))
        embeddings = {}
        for split, data in prepared.items():
            with np.load(folder/f'{split}_embedding.npz', allow_pickle=False) as a:
                np.testing.assert_array_equal(a['source_id'], data['source_id'].numpy())
                embeddings[split] = a['embedding_unit']
        scores = shared.score(embeddings, prepared)
        interior = context.score_on_common_interior(folder, prepared)
        seconds = result['standard']['train_seconds']
        rows.append(dict(context_bins=10, context_ms=250, fold=fold, train_seconds=seconds,
            ms_per_update=1000*seconds/(shared.STEPS-500), peak_gpu_mib=None,
            mean_encoded_windows=result['candidate_slots'],
            **{m:scores[m] for m in shared.METRICS}, **{f'interior_{m}':interior[m] for m in shared.METRICS},
            sampling='full', timing='archived elapsed, updates 500 to 10000', memory_policy='archived'))
    return rows


def summarize(rows):
    shared.original.write_csv(OUTPUT/'fold_comparison.csv', rows)
    summary = []
    for n_bins in (10,20,40):
        for sampling in ('reduced','full'):
            group = [r for r in rows if int(r['context_bins'])==n_bins and r['sampling']==sampling]
            if len(group) != len(shared.FOLDS):
                continue
            result = dict(context_bins=n_bins, sampling=sampling, n_folds=len(group),
                          timing=group[0]['timing'], memory_policy=','.join(sorted({r['memory_policy'] for r in group})))
            for key in ('train_seconds','ms_per_update','peak_gpu_mib','mean_encoded_windows',*shared.METRICS,
                        *(f'interior_{metric}' for metric in shared.METRICS)):
                values = [float(r[key]) for r in group if r.get(key) not in (None,'')]
                result[key] = float(np.mean(values)) if values else None
            summary.append(result)
    shared.original.write_csv(OUTPUT/'comparison.csv', summary)


def wait_for_reduced(wait):
    state_path = context.OUTPUT/'campaign_state.json'
    while state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['status']=='complete' and state['completed']==6:
            return
        if state['status']!='running' or not wait:
            break
        time.sleep(3)
    raise RuntimeError(f'The required reduced sampling campaign is incomplete: {state_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT/'campaign.lock', timeout=0):
        state = dict(status='queued', total=6, completed=0, pid=os.getpid(), current=None, updated=now())
        state_path = OUTPUT/'campaign_state.json'
        atomic_json(state_path, state)
        try:
            wait_for_reduced(args.wait)
            torch.set_num_threads(2)
            original, _ = shared.prepare()
            atomic_json(OUTPUT/'manifest.json', dict(seed=context.SEED, delta=context.DELTA, sigma=2,
                contexts=[10,20,40], updates=shared.STEPS, folds=list(shared.FOLDS),
                optimizer='Adam 3e-4', temperature=1., anchors=512,
                objective='exact CE with all standard candidate windows and all target weights',
                data_reference_sha256=sha256(context.OUTPUT/'manifest.json'),
                memory_policy='regular by default; activation checkpointing on CUDA memory failure',
                code={Path(path).name:sha256(path) for path in (__file__, context.__file__, shared.__file__)}))
            reduced = [dict(r, sampling='reduced', timing='active update time, updates 1 to 10000', memory_policy='regular')
                       for r in read_csv(context.OUTPUT/'fold_comparison.csv')]
            rows = baseline_full(original) + reduced
            summarize(rows)
            state['status'] = 'running'
            for n_bins in (20,40):
                prepared, _ = context.contexts(original, n_bins)
                for fold in shared.FOLDS:
                    state.update(current=dict(context_bins=n_bins, fold=fold), updated=now())
                    atomic_json(state_path, state)
                    print(f'START full sampling context={n_bins} fold={fold}', flush=True)
                    folder, policy = train_full(prepared[fold], n_bins, fold)
                    row = context.record(folder, prepared[fold], n_bins, fold)
                    rows.append(dict(row, sampling='full', timing='active update time, updates 1 to 10000', memory_policy=policy))
                    summarize(rows)
                    state.update(completed=state['completed']+1, updated=now())
                    atomic_json(state_path, state)
                    print(f'COMPLETE full sampling context={n_bins} fold={fold}', flush=True)
                del prepared
            atomic_json(state_path, dict(state, status='complete', current=None, updated=now()))
        except BaseException as error:
            atomic_json(state_path, dict(state, status='failed', error=repr(error), updated=now()))
            raise


if __name__ == '__main__':
    main()
