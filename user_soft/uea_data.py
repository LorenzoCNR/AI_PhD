"""Read the two official UEA archives and gather strictly interior Offset10 windows."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


DATASETS = {
    'NATOPS': (180, 180, 51, 24, 6),
    'PEMS-SF': (267, 173, 144, 963, 7),
}
OFFSETS = torch.arange(-5, 5)
SPLIT_SEED = 42


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_archive(path, dataset, partition):
    n_train, n_test, length, channels, classes = DATASETS[dataset]
    count = {'TRAIN': n_train, 'TEST': n_test}[partition]
    values = np.empty((count, length, channels), dtype=np.float32)
    labels = []
    with ZipFile(path) as archive, archive.open(f'{dataset}_{partition}.ts') as stream:
        for line in stream:
            if line.strip().lower() == b'@data':
                break
        for line in stream:
            if not line.strip() or line.lstrip().startswith(b'#'):
                continue
            features, _, label = line.strip().rpartition(b':')
            if len(labels) >= count or features.count(b':') + 1 != channels:
                raise ValueError(f'Unexpected series count or channel count in {dataset} {partition}')
            row = np.fromstring(features.replace(b':', b','), sep=',', dtype=np.float32)
            if row.size != length * channels or not np.isfinite(row).all():
                raise ValueError(f'Invalid numerical series in {dataset} {partition}, row {len(labels)}')
            values[len(labels)] = row.reshape(channels, length).T
            labels.append(label.decode('ascii'))
    if len(labels) != count or len(set(labels)) != classes:
        raise ValueError(f'Unexpected number of series or classes in {dataset} {partition}')
    return values, np.asarray(labels)


def split_train(count):
    order = np.random.default_rng(SPLIT_SEED).permutation(count)
    n_valid = round(count * .2)
    return np.sort(order[n_valid:]), np.sort(order[:n_valid])


def fit_standardization(values):
    mean = values.mean(axis=(0, 1), dtype=np.float64)
    std = values.std(axis=(0, 1), dtype=np.float64)
    return mean.astype(np.float32), np.where(std > 1e-8, std, 1.).astype(np.float32), std


class InteriorWindows:
    """Store the series once, mapping each valid center to its local time and archive row."""

    def __init__(self, values, trial_ids, device):
        count, self.length, self.channels = values.shape
        if count != len(trial_ids) or len(np.unique(trial_ids)) != count or self.length < 10:
            raise ValueError('Expected independently identified series with at least ten bins')
        self.trial_ids = np.asarray(trial_ids, dtype=np.int64)
        centers = torch.arange(5, self.length - 4)
        self.times = centers.repeat(count)
        self.rows = torch.arange(count).repeat_interleave(len(centers))
        self.trials = torch.from_numpy(self.trial_ids)[self.rows]
        self.sources = self.trials * self.length + self.times
        self.values = torch.as_tensor(values, dtype=torch.float32, device=device)
        self.offsets = OFFSETS.to(device)
        self.index_rows = self.rows.to(device)
        self.index_times = self.times.to(device)
        self.index_trials = self.trials.to(device)

    def metadata(self, candidates):
        return {'time_id': self.index_times[candidates], 'trial_id': self.index_trials[candidates]}

    def windows(self, candidates):
        rows = self.index_rows[candidates, None]
        times = self.index_times[candidates, None] + self.offsets
        return self.values[rows, times]

    def __len__(self):
        return self.times.numel()
