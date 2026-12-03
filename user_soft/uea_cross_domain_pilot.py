"""Frozen, VALID-only Hard/Soft pilot on the two audited UEA datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit

from user_soft import uea_benchmark as benchmark
from user_soft.rat_runner import atomic_json
from user_soft.uea_data import InteriorWindows, fit_standardization, load_archive, sha256
from user_soft.uea_report import write_csv


BENCHMARKS = Path('results/ai_time_series_benchmarks')
ROOT = BENCHMARKS / 'uwave_heartbeat_pilot'
AUDITS = BENCHMARKS / 'alternative_datasets'
STAGES = (0, 500, 1000, 2000, 3000, 5000, 7500, 10000)
SEED = 42
CONFIG = dict(updates=10_000, dim=16, anchors=512, window_length=10, stride=1, delta=10, sigma=2.,
              temperature=.25, pool='complete_candidate_union', seed=SEED, optimizer='Adam',
              learning_rate=3e-4, betas=[.9, .999], epsilon=1e-8, weight_decay=0)
DATASETS = {
    'UWaveGestureLibrary': (120, 320, 315, 3, 8),
    'Heartbeat': (204, 205, 405, 61, 2),
}
AUDIT_PATHS = {'UWaveGestureLibrary': AUDITS / 'motion_extension', 'Heartbeat': AUDITS}
JOBS = list(product(DATASETS, benchmark.ARCHITECTURES, ('hard', 'soft')))
EMPTY_DIGEST = bytes(32)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def archive_for(name):
    return AUDIT_PATHS[name] / 'sources' / f'{name}.zip'


def load_train(name):
    # Register only in this process. The previous runner and its artifacts stay intact.
    benchmark.DATASETS.update(DATASETS)
    return load_archive(archive_for(name), name, 'TRAIN')


class PilotDataset:
    def __init__(self, dataset, frozen, device, original, labels):
        self.dataset, self.device = dataset, device
        self.train_ids = np.asarray(frozen['train_ids'])
        self.valid_ids = np.asarray(frozen['valid_ids'])
        self.train_y, self.valid_y = labels[self.train_ids], labels[self.valid_ids]
        center, scale, _ = fit_standardization(original[self.train_ids])
        self.standardized = (original - center) / scale
        self.train = InteriorWindows(self.standardized[self.train_ids], self.train_ids, device)
        self.valid = InteriorWindows(self.standardized[self.valid_ids], self.valid_ids, device)


def content_hashes(x):
    return [hashlib.sha256(np.ascontiguousarray(row, dtype='<f4')).hexdigest() for row in x]


def batch_digest(previous, batch):
    digest = hashlib.sha256(previous)
    for array in batch:
        digest.update(array.numpy().astype('<i8', copy=False).tobytes())
    return digest.digest()


def replay(dataset):
    sampler = benchmark.sampler_for(dataset.train, CONFIG)
    rng = torch.Generator().manual_seed(SEED)
    digest = EMPTY_DIGEST
    stages = {'0': digest.hex()}
    for step in range(1, CONFIG['updates'] + 1):
        batch = sampler.sample(CONFIG['anchors'], rng)
        if step == 1:
            candidates, anchors = batch
            sample = dataset.train
            anchor_idx = candidates[anchors]
            target = ((sample.times[candidates][None] - sample.times[anchor_idx, None] == CONFIG['delta']) &
                      (sample.trials[candidates][None] == sample.trials[anchor_idx, None]))
            assert target.sum(1).eq(1).all(), 'Every anchor must have +10 in the same trial'
        digest = batch_digest(digest, batch)
        if step in STAGES:
            stages[str(step)] = digest.hex()
    return stages


def freeze(root):
    from user_soft.uea_cross_domain_review import decoder

    experiments = root / 'EXPERIMENT_MANIFEST.json'
    if experiments.is_file():
        frozen = read(experiments)
        if frozen['config'] != CONFIG or frozen['checkpoints'] != list(STAGES):
            raise ValueError('Frozen pilot protocol has changed')
        return frozen
    root.mkdir(exist_ok=True, parents=True)
    splits, sampler, baseline = {}, {}, []
    for name in DATASETS:
        audit = read(source_file := AUDIT_PATHS[name] / 'AUDIT_EVIDENCE.json')[name]
        archive_hash = sha256(archive_for(name))
        if archive_hash != audit['sha256'] or audit['duplicates']['TRAIN–TEST']['exact']:
            raise ValueError(f'Archive or exact-overlap audit mismatch in {source_file}')
        original, labels = load_train(name)
        train_ids, valid_ids = map(np.sort, next(StratifiedShuffleSplit(
            n_splits=1, test_size=.2, random_state=SEED).split(original, labels)))
        hashes = content_hashes(original)
        assert not {hashes[i] for i in train_ids} & {hashes[i] for i in valid_ids}
        info = dict(archive_sha256=archive_hash, train_ids=train_ids.tolist(), valid_ids=valid_ids.tolist(),
                    train_classes={label: int(np.sum(labels[train_ids] == label)) for label in sorted(set(labels))},
                    valid_classes={label: int(np.sum(labels[valid_ids] == label)) for label in sorted(set(labels))},
                    official_test_accessed_for_pilot=False, previous_integrity_audit=source_file.as_posix(),
                    official_train_content_sha256=hashes)
        splits[name] = info
        dataset = PilotDataset(name, info, torch.device('cpu'), original, labels)
        sampler[name] = replay(dataset)
        flattened = dataset.standardized.reshape(len(original), -1)
        tr, va = flattened[train_ids], flattened[valid_ids]
        pca = PCA(n_components=16, svd_solver='randomized', random_state=SEED).fit(tr)
        for mode, inputs in [('Raw SVM', (tr, va)), ('PCA16 SVM', (pca.transform(tr), pca.transform(va))),
                             ('Majority', (None, None))]:
            metrics, _ = decoder(dataset, *inputs)
            baseline.append(dict(dataset=name, method=mode, **metrics))
        print(f'{name}: froze split {len(train_ids)}/{len(valid_ids)}, baseline scores and 10,000-batch replay', flush=True)
    atomic_json(root / 'SPLIT_MANIFEST.json', dict(seed=SEED, method='StratifiedShuffleSplit', datasets=splits))
    write_csv(root / 'BASELINE_STATIC.csv', baseline)
    frozen = dict(config=CONFIG, checkpoints=list(STAGES), jobs=JOBS, batch_replay=sampler,
                  split_manifest_sha256=sha256(root / 'SPLIT_MANIFEST.json'), test_evaluation=False,
                  source_hashes={p: sha256(p) for p in (str(Path(__file__)), 'user_soft/uea_benchmark.py',
                                 'user_soft/uea_data.py', 'user_soft/loss.py',
                                 'codice/figura_2c_trial_safe/run_time_soft.py',
                                 'codice/figura_2c_trial_safe/soft_trial_safe.py')})
    atomic_json(experiments, frozen)
    return frozen


def folder_for(root, job):
    return root / 'fits' / Path(*job) / 'seed_42'


def checkpoint_path(folder, step):
    return folder / f'checkpoint_{step:05d}.pt'


def gpu_snapshot():
    try:
        output = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu,clocks.sm,clocks.mem',
                                          '--format=csv,noheader,nounits'], text=True, timeout=5).strip().split(',')
        return dict(zip(('gpu_temp_c', 'gpu_sm_mhz', 'gpu_mem_mhz'), map(int, output)))
    except (OSError, ValueError, subprocess.SubprocessError):
        return dict(gpu_temp_c=None, gpu_sm_mhz=None, gpu_mem_mhz=None)


def model_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_worker(root, frozen, job):
    torch.set_num_threads(2)
    name, arch, arm = job
    device = torch.device('cuda:0')
    split_path = root / 'SPLIT_MANIFEST.json'
    if sha256(split_path) != frozen['split_manifest_sha256']:
        raise ValueError('Frozen split changed')
    split = read(split_path)['datasets'][name]
    if sha256(archive_for(name)) != split['archive_sha256']:
        raise ValueError('Frozen source archive changed')
    data = PilotDataset(name, split, device, *load_train(name))
    folder = folder_for(root, job)
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(**CONFIG, dataset=name, architecture=arch, arm=arm, device=str(device))
    torch.manual_seed(SEED)
    model = benchmark.make_model(arch, data.train.channels, config['dim'], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], betas=tuple(config['betas']),
                                 eps=config['epsilon'], weight_decay=config['weight_decay'])
    init_hash = model_digest(model)
    batch_rng = torch.Generator().manual_seed(SEED)
    positive_rng = torch.Generator(device=device).manual_seed(SEED + 50000) if arm == 'hard' else None
    sampler = benchmark.sampler_for(data.train, config)
    history, losses, start, seconds, digest = [], [], 0, 0., EMPTY_DIGEST
    saved = [step for step in STAGES if checkpoint_path(folder, step).is_file()]
    if saved:
        state = benchmark._read_checkpoint(checkpoint_path(folder, saved[-1]))
        if state['config'] != config or state['init_sha256'] != init_hash or state['step'] != saved[-1]:
            raise ValueError(f'Changed configuration at {folder}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        batch_rng.set_state(state['batch_generator_rng'])
        if positive_rng is not None:
            positive_rng.set_state(state['positive_rng'])
        torch.set_rng_state(state['torch_cpu_rng'])
        torch.cuda.set_rng_state(state['torch_cuda_rng'], device)
        start, history, losses, seconds = state['step'], state['history'], state['losses'], state['training_seconds']
        digest = bytes.fromhex(state['batch_sha256'])
    for end in (step for step in STAGES if step not in saved):
        latest, counts = [], []
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        benchmark.sync(device)
        tick = perf_counter()
        for step in range(start + 1, end + 1):
            batch = sampler.sample(config['anchors'], batch_rng)
            digest = batch_digest(digest, batch)
            optimizer.zero_grad(set_to_none=True)
            loss, result, *_ = benchmark.objective(model, data.train, batch, config, positive_rng)
            loss.backward()
            optimizer.step()
            latest.append(loss.detach())
            counts.append(len(batch[0]))
            if step % 500 == 0:
                print(f'{name} {arch} {arm} {step}/{config["updates"]} loss={loss.item():.5f}', flush=True)
            del result
        benchmark.sync(device)
        elapsed = perf_counter() - tick if counts else 0.
        seconds += elapsed
        if digest.hex() != frozen['batch_replay'][name][str(end)]:
            raise ValueError(f'Frozen batch replay mismatch at {end}: {job}')
        loss_values = torch.stack(latest).cpu().tolist() if latest else []
        if not np.isfinite(loss_values).all():
            raise FloatingPointError(f'Nonfinite loss before {end}: {job}')
        losses.extend(loss_values)
        gradient = sum(p.grad.detach().square().sum().item() for p in model.parameters() if p.grad is not None) ** .5
        history.append(dict(step=end, training_seconds=seconds, segment_seconds=elapsed,
                            mean_loss=float(np.mean(loss_values)) if counts else None,
                            mean_windows=float(np.mean(counts)) if counts else None,
                            grad_norm=gradient if counts else None, batch_sha256=digest.hex(),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(device), **gpu_snapshot()))
        benchmark._save_checkpoint(checkpoint_path(folder, end), dict(
            format='soft_trial_safe_v1', config=config, step=end, model=model.state_dict(),
            optimizer=optimizer.state_dict(), init_sha256=init_hash, batch_sha256=digest.hex(),
            torch_cpu_rng=torch.get_rng_state(), torch_cuda_rng=torch.cuda.get_rng_state(device),
            batch_generator_rng=batch_rng.get_state(), positive_rng=positive_rng.get_state() if positive_rng is not None else None,
            history=history, losses=losses, training_seconds=seconds))
        print(f'{name} {arch} {arm}: checkpoint {end}, training_seconds={seconds:.1f}', flush=True)
        start = end
    checkpoints = {str(step): sha256(checkpoint_path(folder, step)) for step in STAGES}
    atomic_json(folder / 'manifest.json', dict(config=config, init_sha256=init_hash, batch_sha256=digest.hex(),
                 final_sha256=model_digest(model), checkpoints=checkpoints, diagnostic=history,
                 training_seconds=seconds))


def supervise(root):
    torch.set_num_threads(2)
    frozen = freeze(root)
    if any(sha256(path) != digest for path, digest in frozen['source_hashes'].items()):
        raise ValueError('Frozen fit implementation changed')
    for completed, job in enumerate(JOBS):
        folder = folder_for(root, job)
        atomic_json(root / 'CAMPAIGN_STATE.json', dict(phase='training', completed=completed, total=len(JOBS), current=job))
        if not (folder / 'manifest.json').exists():
            subprocess.run([sys.executable, '-u', '-m', 'user_soft.uea_cross_domain_pilot', '--root', str(root),
                            '--job', *job], check=True)
        manifest = read(folder / 'manifest.json')
        if manifest['batch_sha256'] != frozen['batch_replay'][job[0]][str(CONFIG['updates'])]:
            raise ValueError(f'Invalid completed fit {job}')
    atomic_json(root / 'CAMPAIGN_STATE.json', dict(phase='review', completed=len(JOBS), total=len(JOBS)))
    subprocess.run([sys.executable, '-u', '-m', 'user_soft.uea_cross_domain_review', '--root', str(root)], check=True)
    atomic_json(root / 'CAMPAIGN_STATE.json', dict(phase='awaiting_scientific_review', completed=len(JOBS), total=len(JOBS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--job', nargs=3)
    args = parser.parse_args()
    if args.job is None:
        supervise(args.root)
    else:
        run_worker(args.root, read(args.root / 'EXPERIMENT_MANIFEST.json'), args.job)


if __name__ == '__main__':
    main()
