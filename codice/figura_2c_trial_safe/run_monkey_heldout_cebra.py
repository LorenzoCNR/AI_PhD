"""Fit the native CEBRA Time and Time + XY baselines on active-monkey TRAIN."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cebra
from filelock import FileLock
import numpy as np
from scipy.spatial import cKDTree
import torch

from user_soft.monkey_data import load_train_validation
from user_soft.rat_runner import atomic_json
from .cebra_trial_safe import TrialSafeCEBRA
from .prepare_data import PROJECT, sha256
from .run_monkey_time_sampling_pilot import DEVICE, OUTPUT, STEPS, model_hash


OUTPUT = OUTPUT / 'heldout_sampling_cebra_comparison_seed_42'
ARCHITECTURE = 'offset10-model'
CASES = ('cebra_time', 'cebra_time_xy')
DONOR_SEED = 42003


class PositionIndex:
    """Exact Euclidean nearest-neighbour lookup for CEBRA's 2D time_delta queries."""

    def __init__(self, position):
        self.tree = cKDTree(position.detach().cpu().numpy())

    def search(self, query):
        indices = self.tree.query(query.detach().cpu().numpy(), eps=0.)[1]
        return torch.as_tensor(indices, device=query.device)


class MonkeyCEBRA(TrialSafeCEBRA):
    def _prepare_loader(self, dataset, max_iterations, is_multisession):
        loader, solver_name = super()._prepare_loader(dataset, max_iterations, is_multisession)
        time_distribution = loader.time_distribution if self.hybrid else loader.distribution
        offset = self.time_offsets
        starts = torch.arange(len(dataset) - offset, device=self.device_)
        starts = starts[dataset.trial_ends[starts] >= starts + offset]
        generator = torch.Generator(device=self.device_).manual_seed(getattr(self, '_experiment_seed', 42))

        def sample_prior(num_samples):
            ranks = torch.randint(len(starts), (num_samples,), generator=generator, device=self.device_)
            return starts[ranks]

        # The stock conditional remains an exact +10-bin step. Only starts
        # from which this step stays in the same trial enter the uniform prior.
        time_distribution.sample_prior = sample_prior
        self.eligible_anchor_count = len(starts)
        if self.hybrid:
            behavior = loader.behavior_distribution
            behavior.generator.manual_seed(DONOR_SEED)
            position = dataset.continuous_index
            behavior.time_difference = position[starts + offset] - position[starts]
            behavior.index = PositionIndex(position)
            self.donor_count = len(behavior.time_difference)
        return loader, solver_name


def new_encoder():
    return cebra.models.init(ARCHITECTURE, num_neurons=65, num_units=32, num_output=4).to(DEVICE)


def fit(case, rows, folder, steps, *, time_offset=10, seed=42):
    path = folder / 'manifest.json'
    mixed = case == 'cebra_time_xy'
    config = dict(seed=seed, train_source_sha256=rows.provenance['source_sha256'], steps=steps,
                  model_architecture=ARCHITECTURE, num_hidden_units=32, output_dimension=4,
                  time_offsets=time_offset, batch_size=512, learning_rate=3e-4, temperature=1.,
                  distance='cosine', conditional='time_delta' if mixed else 'time',
                  hybrid=mixed, device=str(DEVICE), cebra_version=cebra.__version__,
                  neural_windows='trial-clamped', temporal_prior=f'same-trial +{time_offset}',
                  behavior_index='exact Euclidean XY cKDTree' if mixed else None)
    if mixed:
        config['behavior_donor_seed'] = DONOR_SEED
    if path.exists():
        record = json.loads(path.read_text())
        if record['config'] != config or any(sha256(folder / name) != digest
                for name, digest in record['artifacts'].items()):
            raise ValueError(f'Existing CEBRA result failed verification: {folder}')
        return record
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    estimator = MonkeyCEBRA(**{key: config[key] for key in (
        'model_architecture', 'num_hidden_units', 'output_dimension', 'time_offsets',
        'batch_size', 'learning_rate', 'temperature', 'distance', 'conditional', 'hybrid',
        'device')}, max_iterations=steps)
    estimator._experiment_seed = seed

    def progress(step, solver):
        print(f'{case} {step + 1}/{steps} elapsed_s={time.perf_counter()-started:.1f}', flush=True)

    expected_init = new_encoder()
    init_digest = model_hash(expected_init)
    del expected_init
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(f'START {case} steps={steps}', flush=True)
    labels = (rows.position_xy.astype(np.float32),) if mixed else ()
    estimator.fit(rows.neural.astype(np.float32), *labels, trial_ids=rows.trial_id,
                  callback=progress, callback_frequency=min(1000, steps))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    gpu_peak = torch.cuda.max_memory_allocated()
    encoder = estimator.model_
    digest = model_hash(encoder)
    loss = np.asarray(estimator.state_dict_['loss'], dtype=np.float64)
    if digest == init_digest or len(loss) != steps or not np.isfinite(loss).all():
        raise ValueError('CEBRA fit has invalid losses or unchanged parameters')
    torch.save(encoder.state_dict(), folder / 'encoder.pt')
    np.save(folder / 'training_loss.npy', loss)
    restored = new_encoder().eval()
    restored.load_state_dict(torch.load(folder / 'encoder.pt', weights_only=True, map_location='cpu'))
    if model_hash(restored) != digest:
        raise ValueError('CEBRA checkpoint did not restore')
    solver = estimator.solver_
    record = dict(config=config, init_sha256=init_digest, final_sha256=digest, active_seconds=elapsed,
                  gpu_peak_allocated_bytes=gpu_peak, first100_loss=float(loss[:100].mean()),
                  final100_loss=float(loss[-100:].mean()), eligible_anchors=estimator.eligible_anchor_count,
                  donor_count=getattr(estimator, 'donor_count', None),
                  behavior_subspace=getattr(solver, 'num_behavior_features', None),
                  time_subspace=4, code_sha256=sha256(Path(__file__)),
                  artifacts={name: sha256(folder / name) for name in ('encoder.pt', 'training_loss.npy')})
    atomic_json(path, record)
    print(f'DONE {case} {elapsed:.2f}s', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=(*CASES, 'both'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = load_train_validation(PROJECT, 'active')['train']
    root = OUTPUT / 'smoke_seeded' if args.smoke else OUTPUT
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / 'cebra.lock'), timeout=0):
        cases = CASES if args.case == 'both' else (args.case,)
        for case in cases:
            fit(case, rows, root / case, 3 if args.smoke else STEPS)


if __name__ == '__main__':
    main()
