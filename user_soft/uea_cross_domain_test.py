"""Score the frozen eight UEA pilot fits on the official TEST partitions."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.svm import SVC

from user_soft import uea_benchmark as benchmark
from user_soft.rat_runner import atomic_json
from user_soft.uea_cross_domain_pilot import (
    DATASETS, ROOT, SEED, archive_for, checkpoint_path, content_hashes, folder_for,
    load_train, model_digest, read,
)
from user_soft.uea_cross_domain_review import pool, read_csv
from user_soft.uea_data import InteriorWindows, fit_standardization, load_archive, sha256
from user_soft.uea_report import write_csv


FINAL_STEP = 10_000
POOLS = {'mean': 16, 'ordered_segments': 64}
BASELINES = ('Majority', 'Raw SVM', 'PCA16 SVM')
LITERATURE = ('TS2Vec', 'SoftCLT', 'DSN', 'InfoTS')


def index_valid(root):
    pooling = read_csv(root / 'POOLING_COMPARISON.csv')
    static = read_csv(root / 'BASELINE_STATIC.csv')
    valid = {}
    for row in pooling:
        step = int(row['step'])
        if step not in (0, FINAL_STEP) or row['pool'] not in POOLS:
            continue
        key = (row['dataset'], row['architecture'], row['arm'], step, row['pool'])
        if key in valid or row['split'] != 'VALID' or int(row['seed']) != SEED:
            raise ValueError(f'Unexpected validation entry: {key}')
        if int(row['decoder_dim']) != POOLS[row['pool']]:
            raise ValueError(f'Unexpected decoder dimension: {key}')
        valid[key] = float(row['svm_c'])
    for name, arch, method in product(DATASETS, benchmark.ARCHITECTURES, POOLS):
        if valid[name, arch, 'hard', 0, method] != valid[name, arch, 'soft', 0, method]:
            raise ValueError('The paired initialization must have an identical validation C')
    if len(valid) != 32:
        raise ValueError('Incomplete VALID pooling selections')
    for row in static:
        key = (row['dataset'], row['method'])
        if key in valid or row['split'] != 'VALID' or row['method'] not in BASELINES:
            raise ValueError(f'Unexpected baseline validation entry: {key}')
        valid[key] = float(row['svm_c']) if row['svm_c'] else None
    return valid


def score(test_y, predictions, abnormal_score):
    return dict(correct=int(np.count_nonzero(test_y == predictions)), test_count=len(test_y),
                accuracy=accuracy_score(test_y, predictions),
                balanced_accuracy=balanced_accuracy_score(test_y, predictions),
                macro_f1=f1_score(test_y, predictions, average='macro', zero_division=0),
                auroc=roc_auc_score(test_y == 'abnormal', abnormal_score)
                if abnormal_score is not None else None)


def score_svm(clf, features, test_y, heartbeat):
    abnormal_score = None
    if heartbeat:
        polarity = 1 if clf.classes_[1] == 'abnormal' else -1
        abnormal_score = polarity * clf.decision_function(features)
    return score(test_y, clf.predict(features), abnormal_score)


def frozen_embeddings(model, data, labels, archive_path, dim):
    with np.load(archive_path, allow_pickle=False) as archive:
        stored = archive['window']
        aligned = (np.array_equal(archive['labels'], labels) and
                   np.array_equal(archive['trial_id'], data.trial_ids) and
                   np.array_equal(archive['source_id'], data.sources.numpy()))
    if not aligned or stored.shape != (len(data), dim) or not np.isfinite(stored).all():
        raise ValueError(f'Misaligned embedding archive: {archive_path}')
    # Check that archived feature order and loaded weights agree with a fresh forward.
    indices = torch.arange(min(len(stored), 512), device=data.values.device)
    with torch.inference_mode():
        regenerated = model(data.windows(indices).transpose(1, 2)).cpu().numpy()
    np.testing.assert_allclose(regenerated, stored[:len(indices)], rtol=2e-4, atol=2e-5,
                               err_msg=str(archive_path))
    return stored.reshape(len(labels), data.length - 9, dim)


def prepare_encoders(root, name, frozen, valid, data, labels, inventory):
    encoders = []
    for arch in benchmark.ARCHITECTURES:
        initial = [read(folder_for(root, (name, arch, arm)) / 'manifest.json')['init_sha256']
                   for arm in ('hard', 'soft')]
        if initial[0] != initial[1]:
            raise ValueError(f'Mismatched Hard/Soft initializations for {name} {arch}')
        for arm, step in (('hard', 0), ('hard', FINAL_STEP), ('soft', FINAL_STEP)):
            folder = folder_for(root, (name, arch, arm))
            manifest = read(folder / 'manifest.json')
            path = checkpoint_path(folder, step)
            digest = sha256(path)
            config = manifest['config']
            if (digest != manifest['checkpoints'][str(step)] or
                    digest != inventory[name, arch, arm, step] or
                    any(config[k] != value for k, value in frozen['config'].items())):
                raise ValueError(f'Checkpoint or configuration mismatch: {path}')
            checkpoint = benchmark._read_checkpoint(path)
            if checkpoint['step'] != step or checkpoint['config'] != config:
                raise ValueError(f'Unexpected checkpoint metadata: {path}')
            dim = config['dim']
            device = data['train'].values.device
            model = benchmark.make_model(arch, data['train'].channels, dim, device)
            model.load_state_dict(checkpoint['model'])
            model.eval().requires_grad_(False)
            if model_digest(model) != manifest['init_sha256' if step == 0 else 'final_sha256']:
                raise ValueError(f'Unexpected weights: {path}')
            windows = [frozen_embeddings(model, split, labels[key], folder / f'{key}_{step:05d}.npz', dim)
                       for key, split in data.items()]
            fit_y = np.concatenate(list(labels.values()))
            classifiers = {}
            for method, width in POOLS.items():
                features = [pool(z, split.trial_ids, method) for z, split in zip(windows, data.values())]
                fit_x = np.concatenate(features)
                if fit_x.shape != (len(fit_y), width):
                    raise ValueError(f'Unexpected shape for {method}')
                c = valid[name, arch, arm, step, method]
                classifiers[method] = SVC(C=c, gamma='scale').fit(fit_x, fit_y)
            encoders.append((arch, arm, step, model, classifiers, digest))
    return encoders


def evaluate_dataset(root, name, frozen, split, valid, inventory, device):
    archive = archive_for(name)
    if sha256(archive) != split['archive_sha256']:
        raise ValueError(f'Frozen archive changed: {archive}')
    raw, y = load_train(name)
    if content_hashes(raw) != split['official_train_content_sha256']:
        raise ValueError(f'Official TRAIN data changed: {name}')
    ids = {part: np.asarray(split[f'{part}_ids']) for part in ('train', 'valid')}
    if not np.array_equal(np.sort(np.concatenate(list(ids.values()))), np.arange(len(y))):
        raise ValueError(f'Internal TRAIN and VALID must partition the official TRAIN: {name}')
    center, scale, _ = fit_standardization(raw[ids['train']])
    normalized = (raw - center) / scale
    data = {part: InteriorWindows(normalized[idx], idx, device) for part, idx in ids.items()}
    labels = {part: y[idx] for part, idx in ids.items()}
    encoders = prepare_encoders(root, name, frozen, valid, data, labels, inventory)

    flattened = normalized.reshape(len(y), -1)
    pca = PCA(n_components=16, svd_solver='randomized', random_state=SEED).fit(flattened[ids['train']])
    fit_ids = np.concatenate(list(ids.values()))
    raw_svm = SVC(C=valid[name, 'Raw SVM'], gamma='scale').fit(flattened[fit_ids], y[fit_ids])
    pca_svm = SVC(C=valid[name, 'PCA16 SVM'], gamma='scale').fit(pca.transform(flattened[fit_ids]), y[fit_ids])
    classes, counts = np.unique(y, return_counts=True)
    majority = classes[counts.argmax()]

    # Only open TEST after fitting every decoder for the current dataset.
    test_raw, test_y = load_archive(archive, name, 'TEST')
    if set(content_hashes(test_raw)) & set(split['official_train_content_sha256']):
        raise ValueError(f'Identical content across official TRAIN and TEST: {name}')
    test_norm = (test_raw - center) / scale
    test_ids = np.arange(len(y), len(y) + len(test_y))
    test = InteriorWindows(test_norm, test_ids, device)
    heartbeat = name == 'Heartbeat'
    results = []
    for arch, arm, step, model, classifiers, digest in encoders:
        _, flat_windows, _ = benchmark.encode(model, test, keep_windows=True)
        windows = flat_windows.reshape(len(test_y), test.length - 9, frozen['config']['dim'])
        for method, clf in classifiers.items():
            features = pool(windows, test_ids, method)
            results.append(dict(dataset=name, split='official TEST', architecture=arch,
                                method='untrained' if step == 0 else arm, step=step, pool=method,
                                decoder_dim=features.shape[1], svm_c=clf.C, checkpoint_sha256=digest,
                                **score_svm(clf, features, test_y, heartbeat)))
    test_flat = test_norm.reshape(len(test_y), -1)
    for method, clf, x in zip(BASELINES, (None, raw_svm, pca_svm), (None, test_flat, pca.transform(test_flat))):
        metrics = (score(test_y, np.full_like(test_y, majority), np.zeros(len(test_y)) if heartbeat else None)
                   if clf is None else score_svm(clf, x, test_y, heartbeat))
        results.append(dict(dataset=name, split='official TEST', architecture=None, method=method, step=None,
                            pool=None, decoder_dim=None if x is None else x.shape[1], svm_c=None if clf is None else clf.C,
                            checkpoint_sha256=None, **metrics))
    print(f'{name}: {len(results)} TEST scores, {len(y)} decoder fit series, {len(test_y)} TEST series', flush=True)
    return results


def main():
    from user_soft.uea_cross_domain_test_figures import render

    torch.set_num_threads(2)
    root = ROOT
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    state = read(root / 'CAMPAIGN_STATE.json')
    if state['completed'] != state['total'] or state['total'] != 8:
        raise ValueError('Expected eight complete pilot fits')
    frozen = read(root / 'EXPERIMENT_MANIFEST.json')
    if frozen['config']['seed'] != SEED or frozen['config']['updates'] != FINAL_STEP:
        raise ValueError('Unexpected frozen campaign settings')
    for file, digest in frozen['source_hashes'].items():
        if sha256(file) != digest:
            raise ValueError(f'Frozen pilot implementation changed: {file}')
    input_names = ('EXPERIMENT_MANIFEST.json', 'SPLIT_MANIFEST.json', 'CHECKPOINT_INVENTORY.csv',
                   'POOLING_COMPARISON.csv', 'BASELINE_STATIC.csv', 'LITERATURE_BENCHMARKS.csv')
    input_hashes = {file: sha256(root / file) for file in input_names}
    if input_hashes['SPLIT_MANIFEST.json'] != frozen['split_manifest_sha256']:
        raise ValueError('Frozen split changed before TEST evaluation')
    splits = read(root / 'SPLIT_MANIFEST.json')['datasets']
    inventory = {(row['dataset'], row['architecture'], row['arm'], int(row['step'])): row['sha256']
                 for row in read_csv(root / 'CHECKPOINT_INVENTORY.csv')}
    valid = index_valid(root)
    literature = read_csv(root / 'LITERATURE_BENCHMARKS.csv')
    scores = [row for name in DATASETS
              for row in evaluate_dataset(root, name, frozen, splits[name], valid, inventory, device)]
    if any(sha256(root / file) != digest for file, digest in input_hashes.items()):
        raise ValueError('A frozen selection input changed during evaluation')
    output = root / 'official_test'
    output.mkdir(exist_ok=True)
    write_csv(output / 'TEST_RESULTS.csv', scores)
    atomic_json(output / 'TEST_PROTOCOL.json', dict(
        seed=SEED, final_step=FINAL_STEP, untrained_step=0, device=str(device), pooling=POOLS,
        decoder_fit='TRAIN + VALID (official TRAIN)', selection='Frozen C from internal VALID',
        svm=dict(kernel='rbf', gamma='scale'), preprocessing='Pilot internal TRAIN standardization and PCA16 basis',
        datasets={name: dict(archive_sha256=splits[name]['archive_sha256'], official_train=shape[0],
                             official_test=shape[1]) for name, shape in DATASETS.items()},
        encoder_updates=0, input_sha256=input_hashes,
    ))
    render(output, scores, literature)


if __name__ == '__main__':
    main()
