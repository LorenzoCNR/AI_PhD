"""Complete the five predeclared seed-46 Time fits in a separate archive."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from user_soft.monkey_data import load_train_validation, load_test_for_export
from user_soft.data import assert_disjoint, sha256
from user_soft.rat_runner import atomic_json
from codice.figura_2c_trial_safe import run_monkey_time_sampling_pilot as soft
from codice.figura_2c_trial_safe import run_monkey_heldout_cebra as ceb
from codice.figura_2c_trial_safe import soft_trial_safe
from codice.figura_2c_trial_safe.run_time_soft import TimeSoftSampler
from codice.figura_2c_trial_safe.score_monkey_time_sampling_pilot import embed, fit_decoders, predictions, metrics
from codice.figura_2c_trial_safe.prepare_data import PROJECT

OUT = PROJECT / 'results/figura_3/campagna_finale/seed_46'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', required=True)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('The completed matched protocol requires CUDA')
    rows = load_train_validation(PROJECT, 'active')
    data = {key: soft.prepared(value) for key, value in rows.items()}
    records = []
    for lag in (10, 100):
        folder = OUT / f'lag_{lag}'
        print(f'SEED 46 LAG {lag}: CEBRA', flush=True)
        ceb.fit('cebra_time', rows['train'], folder/'cebra_time', soft.STEPS, time_offset=lag, seed=46)
        sampler = TimeSoftSampler(data['train']['time_id'], data['train']['trial_id'], time_offset=lag)
        print(f'SEED 46 LAG {lag}: SOFT REDUCED', flush=True)
        sampled = soft.fit('sampled', data['train'], sampler, rows['train'].provenance['source_sha256'],
                           time_offset=lag, output_root=folder, seed=46)
        if lag == 100:
            print('SEED 46 LAG 100: SOFT FULL', flush=True)
            full = soft.fit('full', data['train'], sampler, rows['train'].provenance['source_sha256'],
                            sampled['active_seconds'], time_offset=lag, output_root=folder, seed=46)
            if sampled['init_sha256'] != full['init_sha256'] or sampled['final_batch_rng_sha256'] != full['final_batch_rng_sha256']:
                raise ValueError('Full and Reduced are not paired by initialization and anchor stream')
    rows['test'] = load_test_for_export(PROJECT, 'active')
    assert_disjoint(rows)
    data['test'] = soft.prepared(rows['test'])
    masks = {key: value.valid_mask for key, value in rows.items()}
    train_y = rows['train'].position_xy[masks['train']].astype(float)
    train_d = rows['train'].direction[masks['train']]
    valid_y = rows['valid'].position_xy[masks['valid']].astype(float)
    expected = json.loads((soft.OUTPUT/'heldout_sampling_time_lag_multiseed/provenance.json').read_text(encoding='utf-8'))
    import hashlib
    test_hash = hashlib.sha256(rows['test'].source_id[masks['test']].tobytes()).hexdigest()
    if test_hash != expected['test_support']['sha256']:
        raise ValueError('TEST source IDs differ from archived comparison')
    for lag, cases in ((10, ('cebra_time', 'sampled')), (100, ('cebra_time', 'sampled', 'full'))):
        for case in cases:
            folder = OUT/f'lag_{lag}'/case
            manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            for name, digest in manifest['artifacts'].items():
                if sha256(folder/name) != digest:
                    raise ValueError(f'Artifact hash mismatch: {folder/name}')
            if case == 'cebra_time':
                model = ceb.new_encoder().eval()
                state = torch.load(folder/'encoder.pt', map_location='cpu', weights_only=True)
            else:
                model = soft_trial_safe.make_model('transformer', 65, 4, soft.DEVICE).eval()
                state = torch.load(folder/'step_10000.pt', map_location='cpu', weights_only=True)['model']
            model.load_state_dict(state)
            z = {split: embed(model, rows[split], data[split], masks[split]) for split in ('train','valid','test')}
            decoder = fit_decoders(z['train'], train_y, z['valid'], valid_y)
            pred = predictions(decoder, z['test'], train_y, train_d)
            score = metrics(rows['test'].position_xy[masks['test']], rows['test'].direction[masks['test']], *pred)
            records.append(dict(seed=46, lag_ms=lag, model=case, **score))
            np.savez_compressed(folder/'frozen_embeddings.npz', **z,
                train_source_id=rows['train'].source_id[masks['train']],
                valid_source_id=rows['valid'].source_id[masks['valid']],
                test_source_id=rows['test'].source_id[masks['test']])
    import pandas as pd
    pd.DataFrame(records).to_csv(OUT/'seed46_scores.csv', index=False)
    atomic_json(OUT/'COMPLETED.json', dict(seed=46, n_fits=5, support_sha256=test_hash,
        scores_sha256=sha256(OUT/'seed46_scores.csv'), test_use='frozen decoder evaluation only'))
    print('SEED 46 FIVE FITS AND FROZEN DECODERS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
