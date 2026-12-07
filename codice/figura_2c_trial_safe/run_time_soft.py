"""Fit the original Figure 2C Soft encoder with a Gaussian time-only target."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from user_soft.behavior_only_runner import SPECS as BEHAVIOR_SPECS
from user_soft.loss import evaluate_soft, fit_distance_scales, validate_time_soft_parameters
from user_soft.rat_runner import atomic_json

from . import soft_trial_safe
from .cebra_trial_safe import TrialSafeDataset, trial_bounds
from .prepare_data import DEFAULT_OUTPUT, PROJECT, RATS, SPLITS, sha256


TIME_SOFT_RESULTS = PROJECT / 'results' / 'time_soft'
ROW_FIELDS = ('time_id', 'trial_id', 'source_id')
TEMPERATURE = 1.0
LEARNING_RATE = 3e-4


def _load_prepared(rat, scope, partitions, data_root, *, with_behavior=False):
    manifest = json.loads((data_root / 'data' / 'PREPARED.json').read_text(encoding='utf-8'))
    datasets, hashes = {}, {}
    for split in partitions:
        relative = f'data/{scope}/{rat}/{split}.npz'
        path = data_root / relative
        hashes[split] = sha256(path)
        if hashes[split] != manifest['artifacts'][relative]:
            raise ValueError(f'Prepared split changed: {path}')
        with np.load(path, allow_pickle=False) as arrays:
            datasets[split] = {key: arrays[key] for key in ('neural', *ROW_FIELDS)}
            if with_behavior:
                datasets[split]['behavior'] = arrays['behavior']
    return datasets, hashes


def load_splits(rat, data_root=DEFAULT_OUTPUT, *, with_behavior=False):
    """Read verified prepared splits and check that trials and rows are disjoint."""
    datasets, hashes = _load_prepared(rat, 'split', SPLITS, data_root, with_behavior=with_behavior)
    for index, split in enumerate(SPLITS):
        for other in SPLITS[index + 1:]:
            for key in ('source_id', 'trial_id'):
                if np.intersect1d(datasets[split][key], datasets[other][key]).size:
                    raise ValueError(f'{key} overlap between {split} and {other}')
    return datasets, hashes


def load_recording(rat, data_root=DEFAULT_OUTPUT, *, with_behavior=False):
    """Read the verified full recording."""
    return _load_prepared(rat, 'full', ('full',), data_root, with_behavior=with_behavior)


def prepare_windows(rows):
    """Use the original Offset10 trial edge policy and retain recipient timestamps."""
    dataset = TrialSafeDataset(rows['neural'], (), device='cpu')
    data = {}
    for key in ROW_FIELDS:
        value = np.asarray(rows[key])
        if value.shape != (len(dataset),) or value.dtype.kind not in 'iu':
            raise ValueError(f'{key} must be a one-dimensional integer array aligned to neural rows')
        data[key] = torch.as_tensor(value.astype(np.int64, copy=False))
    dataset.set_trials(rows['trial_id'])
    same_trial = data['trial_id'][1:] == data['trial_id'][:-1]
    if (not torch.all(torch.diff(data['time_id'])[same_trial] == 1)
            or not torch.all(torch.diff(data['source_id'])[same_trial] == 1)
            or len(torch.unique(data['source_id'])) != len(dataset)):
        raise ValueError('Expected consecutive timestamps and source IDs within each trial')
    data['windows'] = dataset.neural[dataset.expand_index(torch.arange(len(dataset)))]
    if 'behavior' in rows:
        behavior = torch.as_tensor(rows['behavior'], dtype=torch.float32)
        if behavior.shape != (len(dataset), 3) or not torch.isfinite(behavior).all():
            raise ValueError('Expected one finite position/right/left vector per row')
        data['behavior'] = behavior
    return data


class TimeSoftSampler:
    """Sample anchors with exact offsets and include their available ±3σ neighborhoods."""

    def __init__(self, time_id, trial_id, time_offset=10, time_sigma=2.):
        validate_time_soft_parameters(time_offset, time_sigma)
        self.trial_id = trial_id
        starts, ends = trial_bounds(trial_id.numpy(), len(time_id))
        times = time_id.numpy()
        # Limit the radius to the largest possible within-trial difference.
        limit = int((times[ends] - times[starts]).max())
        radius = math.ceil(min(3 * float(time_sigma), limit))
        self.first = torch.zeros(len(times), dtype=torch.long)
        self.stop = torch.zeros_like(self.first)
        eligible = torch.zeros(len(times), dtype=torch.bool)
        for first in np.unique(starts):
            last = ends[first] + 1
            trial_times = times[first:last]
            if np.any(np.diff(trial_times) <= 0):
                raise ValueError('timestamps must be strictly increasing within each trial')
            desired = trial_times + time_offset
            lookup = np.searchsorted(trial_times, desired)
            matched = (lookup < len(trial_times)) & (trial_times[lookup.clip(max=len(trial_times)-1)] == desired)
            eligible[first:last] = torch.as_tensor(matched)
            self.first[first:last] = torch.as_tensor(first + np.searchsorted(trial_times, desired - radius))
            self.stop[first:last] = torch.as_tensor(first + np.searchsorted(trial_times, desired + radius, side='right'))
        self.eligible = torch.where(eligible)[0]
        if not len(self.eligible):
            raise ValueError('no training windows have the exact time offset in the same trial')
        self.has_multiple_trials = bool(starts[-1] != 0)

    def sample(self, batch_size, generator):
        anchors = self.eligible[torch.randint(len(self.eligible), (batch_size,), generator=generator)]
        start, stop = self.first[anchors], self.stop[anchors]
        neighborhood = start[:, None] + torch.arange(int((stop - start).max()))
        candidates = [anchors, neighborhood[neighborhood < stop[:, None]]]
        anchor_trials = self.trial_id[anchors]
        if self.has_multiple_trials and torch.all(anchor_trials == anchor_trials[0]):
            negatives = torch.where(self.trial_id != anchor_trials[0])[0]
            candidates.append(negatives[torch.randint(len(negatives), (1,), generator=generator)])
        unique, inverse = torch.unique(torch.cat(candidates), sorted=True, return_inverse=True)
        return unique, inverse[:batch_size]


def fit(train, *, steps, batch_size=512, seed=42, device='cpu', time_offset=10, time_sigma=2.,
        checkpoint_path, checkpoint_every=500, architecture='cnn', mode='time_soft',
        metadata_temperature=.5, scope='split', checkpoint_steps=(), embedding_dim=3,
        loss_fn=None, loss_name=None):
    """Train the original Figure 2C encoder on the supplied timestamps and spikes."""
    if min(steps, batch_size, checkpoint_every) < 1:
        raise ValueError('steps, batch_size and checkpoint_every must be positive')
    if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool) or embedding_dim < 1:
        raise ValueError('embedding_dim must be a positive integer')
    if mode not in ('time_soft', 'time_behavior_soft') or scope not in ('split', 'full'):
        raise ValueError('invalid Soft mode or data scope')
    if any(not isinstance(step, int) or not 1 <= step <= steps for step in checkpoint_steps):
        raise ValueError('checkpoint steps must be integers between 1 and the total updates')
    if (loss_fn is None) != (loss_name is None):
        raise ValueError('A custom loss must have a checkpoint identifier')
    objective = evaluate_soft if loss_fn is None else loss_fn
    with_behavior = mode == 'time_behavior_soft'
    batch_fields = ('time_id', 'trial_id', 'behavior') if with_behavior else ('time_id', 'trial_id')
    specs = BEHAVIOR_SPECS if with_behavior else ()
    scales = (fit_distance_scales(train, specs, split='full_recording' if scope == 'full' else 'train',
                                  source_ids=train['source_id']) if with_behavior else None)
    sampler = TimeSoftSampler(train['time_id'], train['trial_id'], time_offset, time_sigma)
    checkpoint_path = Path(checkpoint_path)
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if architecture == 'cnn':
        encoder_config = dict(encoder='offset10-model', hidden_units=32)
    elif architecture == 'transformer':
        encoder = soft_trial_safe.transformer_runner.frozen_config('trial_safe', 0, seed, 'soft_v1_stable')
        encoder_config = dict(encoder=encoder['architecture'], transformer_settings=encoder['transformer_settings'])
    else:
        raise ValueError("architecture must be 'cnn' or 'transformer'")
    config = dict(mode=mode, time_offset=time_offset, time_sigma=float(time_sigma),
                  architecture=architecture, embedding_dim=embedding_dim, **encoder_config,
                  n_features=train['windows'].shape[-1], temperature=TEMPERATURE, batch_size=batch_size,
                  optimizer='Adam', learning_rate=LEARNING_RATE, seed=seed, device=str(device),
                  torch_version=str(torch.__version__),
                  data_sha256=soft_trial_safe._data_hash(train, {}))
    if loss_name is not None:
        config['loss_variant'] = loss_name
    if with_behavior:
        config.update(metadata_temperature=float(metadata_temperature), behavior_specs=specs,
                      behavior_scales=scales, target_weights={'time': .5, 'behavior': .5})
    record = soft_trial_safe._read_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
    if record is not None and (record['config'] != config or record['step'] > steps
                               or len(record['losses']) != record['step']):
        raise ValueError('checkpoint configuration, training data or requested step mismatch')
    milestones = {step: checkpoint_path.parent / 'checkpoints' / f'step_{step:05d}.pt'
                  for step in checkpoint_steps}
    if record is not None and any(step <= record['step'] and not path.is_file()
                                  for step, path in milestones.items()):
        raise ValueError('a requested checkpoint predates the current state and is unavailable')
    torch.manual_seed(seed)
    model = soft_trial_safe.make_model(architecture, config['n_features'], embedding_dim, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    start, losses = 0, []
    if record is not None:
        model.load_state_dict(record['model'])
        optimizer.load_state_dict(record['optimizer'])
        generator.set_state(record['batch_generator_rng'])
        torch.set_rng_state(record['torch_cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(record['torch_cuda_rng'])
        start, losses = record['step'], list(record['losses'])

    model.train()
    for step in range(start + 1, steps + 1):
        candidates, anchors = sampler.sample(batch_size, generator)
        z = soft_trial_safe._encode(model, train['windows'][candidates].to(device))
        batch = {key: train[key][candidates] for key in batch_fields}
        result = objective(z, batch, specs, mode=mode, anchor_indices=anchors, scales=scales,
                           temperature=TEMPERATURE, metadata_temperature=metadata_temperature,
                           time_offset=time_offset, time_sigma=time_sigma,
                           allow_full_recording_scales=scope == 'full')
        optimizer.zero_grad(set_to_none=True)
        result.loss.backward()
        optimizer.step()
        losses.append(float(result.loss.detach().cpu()))
        if step % checkpoint_every == 0 or step == steps or step in milestones:
            state = dict(format='soft_trial_safe_v1', config=config, scales=scales, step=step,
                model=model.state_dict(), optimizer=optimizer.state_dict(), losses=losses,
                batch_generator_rng=generator.get_state(), torch_cpu_rng=torch.get_rng_state(),
                torch_cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
            if step in milestones:
                soft_trial_safe._save_checkpoint(milestones[step], state)
            soft_trial_safe._save_checkpoint(checkpoint_path, state)
            print(f'update {step}/{steps} loss={losses[-1]:.6f}', flush=True)
    return model, config, losses, len(sampler.eligible)


def export(model, prepared, path, *, metadata=None):
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        embedding = torch.cat([soft_trial_safe._encode(model, chunk.to(device)).cpu()
                               for chunk in prepared['windows'].split(512)])
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, embedding=embedding.numpy(),
                        embedding_unit=F.normalize(embedding, dim=1).numpy(),
                        **{key: prepared[key].numpy() for key in ROW_FIELDS}, **(metadata or {}))
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rat', choices=RATS, default='achilles')
    parser.add_argument('--scope', choices=('split', 'full'), default='split')
    parser.add_argument('--mode', choices=('time_soft', 'time_behavior_soft'), default='time_soft')
    parser.add_argument('--architecture', choices=('cnn', 'transformer'), default='cnn')
    parser.add_argument('--updates', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--time-offset', type=int, default=10)
    parser.add_argument('--time-sigma', type=float, default=2.)
    parser.add_argument('--metadata-temperature', type=float, default=.5)
    parser.add_argument('--checkpoint-steps', type=int, nargs='+', default=())
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if not any(root.resolve() in output.parents for root in (TIME_SOFT_RESULTS, PROJECT / 'tmp')):
        parser.error('--output must be a new run directory under results/time_soft or tmp')
    checkpoint = output / 'checkpoint.pt'
    if output.exists() and not checkpoint.exists() and any(output.iterdir()):
        raise ValueError(f'Output contains files from another run: {output}')
    if args.scope == 'full':
        datasets, hashes = load_recording(args.rat, with_behavior=args.mode == 'time_behavior_soft')
        training_split = 'full'
    else:
        datasets, hashes = load_splits(args.rat, with_behavior=args.mode == 'time_behavior_soft')
        training_split = 'train'
    train = datasets[training_split]
    model, config, losses, eligible = fit(
        prepare_windows(train), steps=args.updates, batch_size=args.batch_size,
        seed=args.seed, device=args.device, time_offset=args.time_offset, time_sigma=args.time_sigma,
        checkpoint_path=checkpoint, architecture=args.architecture, mode=args.mode,
        metadata_temperature=args.metadata_temperature, scope=args.scope, checkpoint_steps=args.checkpoint_steps)
    for split, rows in datasets.items():
        export(model, prepare_windows(rows), output / f'{split}_embedding.npz')
    history = output / 'training_history.csv'
    temporary = history.with_suffix('.partial.csv')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('update', 'train_loss'))
        writer.writerows(enumerate(losses, start=1))
    temporary.replace(history)
    artifacts = [checkpoint, history, *(output / f'{s}_embedding.npz' for s in datasets),
                 *(output / 'checkpoints' / f'step_{s:05d}.pt' for s in args.checkpoint_steps)]
    atomic_json(output / 'manifest.json', dict(
        rat=args.rat, scope=args.scope, fold=0 if args.scope == 'split' else None,
        config=config, updates=len(losses), train_rows=len(train['time_id']), eligible_train_anchors=eligible,
        input_split_sha256=hashes, training_split=training_split,
        sampler='uniform with replacement over anchors with exact time offset; include same-trial ±ceil(3 sigma) bins',
        artifacts={p.relative_to(output).as_posix(): sha256(p) for p in artifacts}))


if __name__ == '__main__':
    main()
