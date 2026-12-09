"""Run only the preregistered Achilles temperature cells, with no TEST scoring."""
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from codice.figura_2c_trial_safe import run_achilles_time_soft_2d as original
from codice.figura_2c_trial_safe import run_time_soft as temporal
from user_soft.data import sha256
from user_soft.rat_runner import atomic_json

ROOT = original.ROOT
OUT = ROOT / 'results/parameter_optimization/temperature_preflight'
DEVICE = original.DEVICE
STEPS = original.CHECKPOINT_STEPS
SEED = 42
MODES = ('time_soft', 'time_behavior_soft')
ARCHITECTURES = ('cnn', 'transformer')
TEMPERATURES = (1., .5, .25)
SPLITS = ('train', 'valid')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def relative(path):
    return str(path.relative_to(ROOT).as_posix()) if path.is_relative_to(ROOT) else str(path)


def prepare_folds():
    from cebra.datasets.hippocampus import SingleRatTrialSplitDataset
    folds = {}
    for fold in original.FOLDS:
        complete = SingleRatTrialSplitDataset(name='achilles', split_no=fold, split='all', root=ROOT/'data')
        lookup = {(s.start, s.stop): i for i, s in enumerate(complete.selected_indices)}
        folds[fold] = {}
        for split in SPLITS:
            data = SingleRatTrialSplitDataset(name='achilles', split_no=fold, split=split, root=ROOT/'data')
            slices = data.selected_indices
            ids = np.concatenate([np.arange(s.start, s.stop) for s in slices])
            raw = dict(neural=data.neural.numpy(), behavior=data.continuous_index.numpy(), source_id=ids,
                time_id=np.concatenate([np.arange(s.stop-s.start) for s in slices]),
                trial_id=np.concatenate([np.full(s.stop-s.start, lookup[s.start,s.stop]) for s in slices]))
            reference = original.REFERENCE / f'fold_{fold}/soft_v1_stable/seed_42/{split}_embedding.npz'
            with np.load(reference, allow_pickle=False) as archive:
                np.testing.assert_array_equal(raw['source_id'], archive['source_id'])
                np.testing.assert_array_equal(raw['behavior'], archive['behavior'])
            np.testing.assert_array_equal(raw['neural'], complete.neural.numpy()[ids])
            folds[fold][split] = temporal.prepare_windows(raw)
        for key in ('trial_id', 'source_id'):
            assert not np.intersect1d(folds[fold]['train'][key], folds[fold]['valid'][key]).size
    return folds


def training_batch(prepared, mode):
    train = prepared['train']
    return train if mode == 'time_behavior_soft' else {k: v for k, v in train.items() if k != 'behavior'}


def directory(mode, arch, fold, temperature):
    root = original.OUTPUT if temperature == 1 else OUT / f'tau_{temperature:g}'
    return original.cell_directory(root, SEED, fold, mode, arch)


def checkpoints(folder):
    return {step: folder/'checkpoints'/f'step_{step:05}.pt' for step in STEPS}


def verify_reference(folder, prepared, mode, arch, fold):
    record = load_json(folder/'decoding.json')
    config = record['config']
    train = training_batch(prepared, mode)
    expected = dict(mode=mode, architecture=arch, embedding_dim=3, seed=SEED, temperature=1.,
        time_offset=10, time_sigma=2., optimizer='Adam', learning_rate=3e-4, batch_size=512,
        data_sha256=temporal.soft_trial_safe._data_hash(train, {}))
    if mode == 'time_behavior_soft':
        expected.update(metadata_temperature=.5, target_weights={'time':.5,'behavior':.5})
    if any(config[key] != value for key, value in expected.items()) or record['row']['fold'] != fold:
        raise ValueError(f'Incompatible Full reference: {folder}')
    if config['torch_version'] != str(torch.__version__):
        raise ValueError(f'PyTorch runtime differs from original: {config["torch_version"]}')
    paths = checkpoints(folder)
    for step, path in paths.items():
        assert sha256(path) == record['artifacts'][path.relative_to(folder).as_posix()]
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert saved['step'] == step and len(saved['losses']) == step and saved['config'] == config
    for split in SPLITS:
        path = folder / f'{split}_embedding.npz'
        assert sha256(path) == record['artifacts'][path.name]
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['source_id'], prepared[split]['source_id'].numpy())
    return config, {str(step):sha256(path) for step, path in paths.items()}


def model_digest(model):
    h = hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initialize(arch, train, folder):
    path = folder/'initial_state.pt'
    torch.manual_seed(SEED)
    model = temporal.soft_trial_safe.make_model(arch, train['windows'].shape[-1], 3, DEVICE)
    h = model_digest(model)
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert saved['model_sha256'] == h
    else:
        temporal.soft_trial_safe._save_checkpoint(path, dict(model=model.state_dict(), model_sha256=h, step=0))
    return h


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    schedule = list(itertools.product(original.FOLDS, MODES, ARCHITECTURES))
    with FileLock(OUT/'training.lock', timeout=0):
        folds = prepare_folds()
        verified = {}
        for fold, mode, arch in schedule:
            folder = directory(mode, arch, fold, 1.)
            config, evidence = verify_reference(folder, folds[fold], mode, arch, fold)
            verified[f'{fold}/{mode}/{arch}'] = dict(config=config, source=relative(folder), checkpoint_sha256=evidence)
        atomic_json(OUT/'REFERENCE_VERIFICATION.json', verified)
        print(f'Verified {len(verified)} historical references. Starting 24 additional fits.', flush=True)
        complete = 0
        for fold, mode, arch in schedule:
            train = training_batch(folds[fold], mode)
            for tau in TEMPERATURES[1:]:
                folder = directory(mode,arch,fold,tau)
                folder.mkdir(parents=True,exist_ok=True)
                done = folder/'FIT.json'
                if done.exists():
                    complete += 1
                    continue
                state = dict(status='running', pid=os.getpid(), completed=complete, total=24,
                    current=dict(fold=fold, mode=mode, architecture=arch, temperature=tau))
                atomic_json(OUT/'TRAINING_STATE.json', state)
                initial_hash = initialize(arch, train, folder)
                temporal.TEMPERATURE = tau
                print(f'START {complete+1}/24 {state["current"]}', flush=True)
                started = time.monotonic()
                _, config, losses, eligible = temporal.fit(train, steps=10000, batch_size=512, seed=SEED, device=DEVICE,
                    time_offset=10,time_sigma=2.,checkpoint_path=folder/'checkpoint.pt',architecture=arch,mode=mode,
                    metadata_temperature=.5,scope='split',checkpoint_steps=STEPS)
                ref = verified[f'{fold}/{mode}/{arch}']['config']
                assert {k:v for k,v in config.items() if k!='temperature'} == {k:v for k,v in ref.items() if k!='temperature'}
                assert len(losses)==10000 and np.isfinite(losses).all()
                original.write_csv(folder/'training_history.csv',[dict(update=i,train_loss=v) for i,v in enumerate(losses,1)])
                atomic_json(done,dict(config=config, steps=len(losses), eligible_train_anchors=eligible, initial_model_sha256=initial_hash,
                    checkpoint_sha256={str(step):sha256(path) for step,path in checkpoints(folder).items()},
                    elapsed_seconds_this_invocation=time.monotonic()-started))
                complete += 1
                print(f'COMPLETE {complete}/24', flush=True)
        atomic_json(OUT/'TRAINING_STATE.json', dict(status='complete', completed=complete, total=24))


if __name__ == '__main__':
    main()
