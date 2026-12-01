"""Paired Achilles Soft sampling experiment on the Figure 2D splits."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock
from sklearn.metrics import balanced_accuracy_score, r2_score

from cebra_replica.rat_rebuild_1e_ed4_metrics_10seed import decode
from user_soft.behavior_only_runner import SPECS
from user_soft.data import load_official_splits, sha256
from user_soft.loss import evaluate_soft, fit_distance_scales
from user_soft.rat_runner import atomic_json, now

from . import run_achilles_time_soft_2d as original
from . import run_time_soft as temporal
from . import soft_trial_safe as encoder


ROOT = original.ROOT
OUTPUT = ROOT / 'results/parameter_optimization/sampling/achilles/reduced_delta10_delta20'
SEEDS = (42, 44, 47)
FOLDS = (0, 1, 2)
STEPS = 10_000
INTERVAL = 500
DEVICE = torch.device('cuda:0')
MODES = ('time_soft', 'time_behavior_soft', 'direction_position')
ARCHITECTURES = ('cnn', 'transformer')
METRICS = ('joint_r2', 'position_r2', 'direction_bacc', 'position_error_cm')


def prepare():
    prepared, references = original.prepare_folds()
    for fold in FOLDS:
        rows = load_official_splits(ROOT, 'achilles', fold)
        for split, data in prepared[fold].items():
            for key in ('source_id', 'trial_id', 'behavior'):
                np.testing.assert_array_equal(data[key].numpy(), getattr(rows[split], key))
            neural = torch.as_tensor(rows[split].neural)
            centers = torch.arange(len(neural)).clamp(5, len(neural) - 5)
            data['legacy_windows'] = neural[centers[:, None] + torch.arange(-5, 5)]
        for a, b in itertools.combinations(prepared[fold].values(), 2):
            for key in ('source_id', 'trial_id'):
                if np.intersect1d(a[key].numpy(), b[key].numpy()).size:
                    raise ValueError(f'{key} overlap in fold {fold}')
    return prepared, references


def make_batch(data, sampler, rng):
    if sampler is not None:
        return sampler.sample(512, rng)
    return torch.randint(len(data['source_id']), (512,), generator=rng), torch.arange(512)


def exact(model, data, batch, mode, delta, scales):
    indices, anchors = batch
    windows = 'legacy_windows' if mode == 'direction_position' else 'windows'
    z = encoder._encode(model, data[windows][indices.to(data[windows].device)].to(DEVICE))
    if mode == 'direction_position':
        return evaluate_soft(z, {'behavior': data['behavior'][indices.to(data['behavior'].device)]},
                             SPECS, scales=scales, temperature=1., metadata_temperature=.5)
    fields = ('time_id', 'trial_id', 'behavior') if mode == 'time_behavior_soft' else ('time_id', 'trial_id')
    metadata = {key: data[key][indices.to(data[key].device)] for key in fields}
    return evaluate_soft(z, metadata, SPECS if scales else (), scales=scales, temperature=1.,
                         metadata_temperature=.5, mode=mode, anchor_indices=anchors,
                         time_offset=delta, time_sigma=2.)


def reduced(model, data, batch, mode, delta, scale, rng):
    indices, anchors = (value.to(DEVICE) for value in batch)
    behavior_only = mode == 'direction_position'
    K = len(indices)
    if behavior_only:
        anchors = anchors[torch.randperm(len(anchors), generator=rng, device=DEVICE)[:256]]
    shared = torch.randperm(K, generator=rng, device=DEVICE)[:min(K, 256 if behavior_only else 512)]
    mask = anchors[:, None] != shared[None, :]

    parts = [anchors, shared]
    if not behavior_only:
        stamps, trials = data['time_id'][indices], data['trial_id'][indices]
        residual = stamps[None, :] - stamps[anchors, None] - delta
        same_trial = trials[anchors, None] == trials[None, :]
        valid = same_trial & (anchors[:, None] != torch.arange(K, device=DEVICE))
        weights = torch.exp(-.5 * (residual.float() / 2.).square()).masked_fill(~valid, 0.)
        parts.append(torch.multinomial(weights, 1, generator=rng).flatten())

    # Deduplicate slots, not source IDs: repeated behavioral slots have independent dropout.
    encoded, inverse = torch.unique(torch.cat(parts), sorted=True, return_inverse=True)
    groups = inverse.split([len(part) for part in parts])
    windows = data['legacy_windows' if behavior_only else 'windows']
    z = F.normalize(encoder._encode(model, windows[indices[encoded]]), dim=1)
    a, s = groups[:2]
    logits = z[a] @ z[s].T
    log_z = logits.masked_fill(~mask, -torch.inf).logsumexp(1) + math.log(K / len(shared))
    loss = log_z
    if not behavior_only:
        positive_scores = (z[a] * z[groups[2]]).sum(1)
        loss = loss - (.5 if mode == 'time_behavior_soft' else 1.) * positive_scores
    if mode != 'time_soft':
        behavior = data['behavior'][indices]
        log_weights = -torch.cdist(behavior[anchors], behavior[shared]) / (scale * .5)
        q = log_weights.masked_fill(~mask, -torch.inf).softmax(dim=1)
        loss = loss - (.5 if mode == 'time_behavior_soft' else 1.) * (q * logits).sum(1)
    return loss.mean(), len(encoded), K


def fixed_batches(prepared, mode, delta):
    batches = {}
    for split in ('train', 'valid'):
        data = prepared[split]
        sampler = (None if mode == 'direction_position' else
                   temporal.TimeSoftSampler(data['time_id'], data['trial_id'], delta))
        rng = torch.Generator().manual_seed(9420)
        batches[split] = [make_batch(data, sampler, rng) for _ in range(3)]
    return batches


@torch.no_grad()
def diagnostic(model, prepared, batches, mode, delta, scales, update, seconds, arm):
    model.eval()
    measured = []
    for split, group in batches.items():
        values = []
        for batch in group:
            out = exact(model, prepared[split], batch, mode, delta, scales)
            entropy = -(out.Q * out.Q.clamp_min(torch.finfo(out.Q.dtype).tiny).log()).sum(1).mean()
            values.append((float(out.loss), float(entropy)))
        ce, entropy = np.mean(values, axis=0)
        measured.append(dict(arm=arm, split=split, update=update, train_seconds=seconds,
                             ce_exact=float(ce), h_q=float(entropy), kl_exact=float(ce-entropy)))
    model.train()
    return measured


def baseline_source(mode, arch, seed, fold):
    if mode == 'direction_position':
        directory = (original.REFERENCE.parent.parent.parent / arch / 'stage02_embedding' /
                     'achilles' / f'fold_{fold}' / 'soft_v1_stable' / f'seed_{seed}')
        export = json.loads((directory / 'EXPORT_CELL_MANIFEST.json').read_text())
        checkpoint = ROOT / export['checkpoint_path']
        if sha256(checkpoint) != export['checkpoint_sha256']:
            raise ValueError(f'Standard checkpoint hash mismatch: {checkpoint}')
        manifest = json.loads((checkpoint.parent / 'manifest.json').read_text())
        return directory, {STEPS: checkpoint}, manifest['fit_seconds'], 'recorded fit_seconds', manifest
    directory = original.OUTPUT / 'fits' / f'seed_{seed}' / mode / arch / f'fold_{fold}'
    record = json.loads((directory / 'decoding.json').read_text())
    checkpoints = {step: directory / 'checkpoints' / f'step_{step:05}.pt' for step in original.CHECKPOINT_STEPS}
    for path in checkpoints.values():
        if sha256(path) != record['artifacts'][path.relative_to(directory).as_posix()]:
            raise ValueError(f'Standard checkpoint hash mismatch: {path}')
    seconds = checkpoints[STEPS].stat().st_mtime - checkpoints[500].stat().st_mtime
    return directory, checkpoints, seconds, 'archived checkpoint elapsed updates 500 to 10000', record


def score(embeddings, prepared):
    data = [(embeddings[split], prepared[split]['behavior'].numpy()) for split in ('train', 'valid', 'test')]
    k, validation, joint, error = decode(*data, device=DEVICE)
    train, test, labels = data[0], data[2][0], data[2][1]
    reference = F.normalize(torch.as_tensor(train[0], device=DEVICE), dim=1)
    x = F.normalize(torch.as_tensor(test, device=DEVICE), dim=1)
    neighbors = np.concatenate([(chunk @ reference.T).topk(25).indices[:, :k].cpu().numpy()
                                for chunk in x.split(512)])
    position = train[1][neighbors, 0].mean(axis=1)
    votes = train[1][:, 1:].argmax(1)[neighbors].sum(axis=1)
    direction = votes > k / 2
    return dict(selected_k=k, validation_r2=validation, joint_r2=joint, position_error_cm=error*100,
                position_r2=float(r2_score(labels[:, 0], position)),
                direction_bacc=float(balanced_accuracy_score(labels[:, 1:].argmax(1), direction)))


def standard_result(model, prepared, batches, mode, arch, seed, fold, scales):
    directory, checkpoints, seconds, timing, record = baseline_source(mode, arch, seed, fold)
    embeddings = {}
    for split, data in prepared.items():
        with np.load(directory / f'{split}_embedding.npz', allow_pickle=False) as old:
            np.testing.assert_array_equal(old['source_id'], data['source_id'].numpy())
            if 'behavior' in old:
                np.testing.assert_array_equal(old['behavior'], data['behavior'].numpy())
            embeddings[split] = old['embedding_unit' if 'embedding_unit' in old else 'embedding']
    comparison = score(embeddings, prepared)
    comparison.update(train_seconds=seconds, timing_definition=timing)
    curves = []
    for step, checkpoint in checkpoints.items():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'])
        elapsed = (checkpoint.stat().st_mtime - checkpoints[500].stat().st_mtime
                   if 500 in checkpoints else seconds)
        curves.extend(diagnostic(model, prepared, batches, mode, 10, scales, step, elapsed, 'standard'))
    if mode == 'direction_position':
        history = record['history']
    else:
        with (directory / 'training_history.csv').open(newline='') as stream:
            history = list(csv.DictReader(stream))
    return comparison, curves, [float(row['train_loss']) for row in history]


def train_cell(prepared, seed, fold, mode, arch, delta, steps):
    folder = OUTPUT / 'fits' / f'seed_{seed}' / mode / arch / f'delta_{delta}' / f'fold_{fold}'
    result_path = folder / 'result.json'
    if result_path.exists():
        return json.loads(result_path.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    data = prepared['train']
    scales = (None if mode == 'time_soft' else fit_distance_scales(data, SPECS, source_ids=data['source_id']))
    scale = None if scales is None else scales['scales'][0]['scale']
    sampler = (None if mode == 'direction_position' else
               temporal.TimeSoftSampler(data['time_id'], data['trial_id'], delta))
    gpu_data = {key: value.to(DEVICE) for key, value in data.items()}
    batches = fixed_batches(prepared, mode, delta)
    config = dict(seed=seed, fold=fold, mode=mode, architecture=arch, delta=delta, steps=steps,
                  source_sha256=encoder._data_hash(data, {}), runner_sha256=sha256(__file__))
    torch.manual_seed(seed)
    model = encoder.make_model(arch, data['windows'].shape[-1], 3, DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    batch_rng = torch.Generator().manual_seed(seed)
    draw_rng = torch.Generator(device=DEVICE).manual_seed(seed+42_000)
    checkpoint = folder / 'checkpoint.pt'
    history, curves, elapsed, start = [], [], 0., 0
    if checkpoint.exists():
        saved = encoder._read_checkpoint(checkpoint)
        if saved['config'] != config:
            raise RuntimeError(f'Incompatible checkpoint: {checkpoint}')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        batch_rng.set_state(saved['batch_rng'])
        draw_rng.set_state(saved['draw_rng'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        history, curves, elapsed, start = (saved[key] for key in ('history','curves','elapsed','step'))
    else:
        curves = diagnostic(model, prepared, batches, mode, delta, scales, 0, 0., 'reduced')
    pending = []
    torch.cuda.reset_peak_memory_stats(DEVICE)
    peak_bytes = torch.cuda.max_memory_allocated(DEVICE)
    torch.cuda.synchronize(DEVICE)
    started = time.perf_counter()
    model.train()
    for step in range(start+1, steps+1):
        batch = make_batch(data, sampler, batch_rng)
        optimizer.zero_grad(set_to_none=True)
        loss, encoded, K = reduced(model, gpu_data, batch, mode, delta, scale, draw_rng)
        loss.backward()
        if step == 1:
            if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all()
                                                    for p in model.parameters() if p.requires_grad):
                raise FloatingPointError('Initial update produced a nonfinite loss or gradient')
            if not any(torch.count_nonzero(p.grad) for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('Initial update produced no gradient')
        optimizer.step()
        pending.append((loss.detach(), encoded, K))
        if step % INTERVAL == 0 or step == steps:
            sample_losses = torch.stack([item[0] for item in pending]).cpu().tolist()
            elapsed += time.perf_counter() - started
            if not all(math.isfinite(value) for value in sample_losses):
                raise FloatingPointError('Nonfinite training loss within the latest block')
            for value, (_, used, total) in zip(sample_losses, pending):
                history.append(dict(update=len(history)+1, train_loss=value, encoded_windows=used, candidate_slots=total))
            pending.clear()
            peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(DEVICE))
            curves.extend(diagnostic(model, prepared, batches, mode, delta, scales, step, elapsed, 'reduced'))
            encoder._save_checkpoint(checkpoint, dict(format='soft_trial_safe_v1', config=config,
                model=model.state_dict(), optimizer=optimizer.state_dict(), history=history, curves=curves,
                elapsed=elapsed, step=step, batch_rng=batch_rng.get_state(), draw_rng=draw_rng.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
            original.write_csv(folder / 'sampled_training.csv', history)
            original.write_csv(folder / 'exact_loss.csv', curves)
            print(f'update {step}/{steps} train_seconds={elapsed:.2f} sampled_ce={np.mean(sample_losses):.5f}', flush=True)
            torch.cuda.synchronize(DEVICE)
            started = time.perf_counter()
    comparison = None
    if steps == STEPS or steps <= 20:
        exports = {}
        for split, split_data in prepared.items():
            use = dict(split_data)
            if mode == 'direction_position':
                use['windows'] = use['legacy_windows']
            export_path = folder / f'{split}_embedding.npz'
            temporal.export(model, use, export_path)
            with np.load(export_path) as a:
                np.testing.assert_array_equal(a['source_id'], split_data['source_id'].numpy())
                exports[split] = a['embedding_unit']
        comparison = score(exports, prepared)
    result = dict(seed=seed, fold=fold, mode=mode, architecture=arch, delta=delta, steps=steps,
                  reduced_seconds=elapsed, encoded_windows=float(np.mean([r['encoded_windows'] for r in history])),
                  candidate_slots=float(np.mean([r['candidate_slots'] for r in history])),
                  peak_gpu_bytes=peak_bytes, reduced=comparison)
    if (steps == STEPS or steps <= 20) and delta in (0, 10):
        baseline, standard_curves, standard_history = standard_result(model, prepared, batches, mode, arch, seed, fold, scales)
        original.write_csv(folder / 'exact_loss.csv', curves+standard_curves)
        original.write_csv(folder / 'standard_training.csv', [dict(update=i, train_loss=v)
                           for i, v in enumerate(standard_history, 1)])
        result['standard'] = baseline
    atomic_json(result_path, result)
    return result


def write_summary(rows):
    keys = ('seed','fold','mode','architecture','delta','steps','reduced_seconds','encoded_windows','candidate_slots','peak_gpu_bytes')
    cells = []
    for row in rows:
        standard = row.get('standard', {})
        cells.append({**{key:row[key] for key in keys},
                      **{f'reduced_{m}':(row['reduced'] or {}).get(m) for m in METRICS},
                      **{f'standard_{m}':standard.get(m) for m in (*METRICS,'train_seconds','timing_definition')}})
    original.write_csv(OUTPUT / 'fold_comparison.csv', cells)
    seed_rows = []
    for seed, mode, architecture, delta in sorted({tuple(r[k] for k in ('seed','mode','architecture','delta')) for r in cells}):
        group = [r for r in cells if (r['seed'],r['mode'],r['architecture'],r['delta'])==(seed,mode,architecture,delta)]
        if len(group) != 3:
            continue
        data = dict(seed=seed, mode=mode, architecture=architecture, delta=delta, n_folds=3)
        for key in ('reduced_seconds','standard_train_seconds','encoded_windows', 'candidate_slots',
                    *(f'{arm}_{m}' for arm in ('reduced','standard') for m in METRICS)):
            data[key] = float(np.mean([r[key] for r in group])) if all(r[key] is not None for r in group) else None
        seed_rows.append(data)
    original.write_csv(OUTPUT / 'seed_comparison.csv', seed_rows)
    summaries = []
    for mode, architecture, delta in sorted({tuple(r[k] for k in ('mode','architecture','delta')) for r in seed_rows}):
        group = [r for r in seed_rows if (r['mode'],r['architecture'],r['delta'])==(mode,architecture,delta)]
        summaries.append(dict(mode=mode, architecture=architecture, delta=delta, n_seeds=len(group),
            **{key:float(np.median([r[key] for r in group])) if all(r[key] is not None for r in group) else None
               for key in group[0] if key not in ('seed','mode','architecture','delta','n_folds')}))
    original.write_csv(OUTPUT / 'comparison.csv', summaries)


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--seed', type=int, choices=SEEDS, action='append')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--drop-delta20', action='store_true', help='Finish only the retained conditions')
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    if args.steps != STEPS and not args.smoke:
        parser.error('Use --smoke for a short run')
    if not 0 < args.steps <= STEPS:
        parser.error('Invalid number of steps')
    torch.set_num_threads(2)
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / 'campaign.lock', timeout=0):
        prepared, references = prepare()
        seeds = tuple(args.seed or SEEDS)
        offsets = (10, 0) if args.drop_delta20 else (10, 0, 20)
        variants = [(mode, arch, delta) for delta in offsets for mode in MODES for arch in ARCHITECTURES
                    if (mode == 'direction_position') == (delta == 0)]
        schedule = [(seed, fold, mode, arch, delta) for seed in seeds for mode, arch, delta in variants
                    for fold in ((0,) if args.smoke else FOLDS)]
        manifest = dict(seeds=seeds, folds=FOLDS, variants=variants, updates=args.steps, smoke=args.smoke,
                        support_sha256=references, runner_sha256=sha256(__file__),
                        device=torch.cuda.get_device_name(DEVICE), baseline_delta=10,
                        dropped_deltas=[20] if args.drop_delta20 else [],
                        denominator='uniform without replacement, shared, expansion K/m; diagonal masked',
                        temporal_target='one draw from original Gaussian target, other trials excluded',
                        behavior_target='original behavior kernel normalized on the shared sample',
                        timing='reduced active update time; historical comparator has separate timing definition')
        path = OUTPUT / ('campaign_manifest_delta10.json' if args.drop_delta20 else 'campaign_manifest.json')
        standardized = json.loads(json.dumps(manifest))
        if path.exists() and json.loads(path.read_text()) != standardized:
            raise ValueError('Output already belongs to a different campaign')
        atomic_json(path, manifest)
        def result_key(row):
            return tuple(row[key] for key in ('seed', 'fold', 'mode', 'architecture', 'delta'))

        existing = ([json.loads(path.read_text(encoding='utf-8'))
                     for path in (OUTPUT / 'fits').glob('seed_*/*/*/delta_*/fold_*/result.json')]
                    if args.drop_delta20 else [])
        available = {result_key(row): row for row in existing}
        state = dict(status='running', pid=os.getpid(), total=len(schedule), completed=0,
                     archived_delta20=sum(row['delta'] == 20 for row in existing), updated=now())
        results = []
        try:
            for seed, fold, mode, arch, delta in schedule:
                current = dict(seed=seed, fold=fold, mode=mode, architecture=arch, delta=delta)
                state.update(current=current, updated=now())
                atomic_json(OUTPUT / 'campaign_state.json', state)
                print(f'START {len(results)+1}/{len(schedule)} {current}', flush=True)
                result = train_cell(prepared[fold], seed, fold, mode, arch, delta, args.steps)
                results.append(result)
                available[result_key(result)] = result
                write_summary(list(available.values()))
                state.update(completed=len(results), updated=now())
                atomic_json(OUTPUT / 'campaign_state.json', state)
                print(f'COMPLETE {len(results)}/{len(schedule)} {current}', flush=True)
                if not any(row[0] == seed for row in schedule[len(results):]):
                    print(f'SEED {seed} COMPLETE', flush=True)
        except BaseException as error:
            atomic_json(OUTPUT / 'campaign_state.json', dict(state, status='failed', error=repr(error), updated=now()))
            raise
        atomic_json(OUTPUT / 'campaign_state.json', dict(state, status='complete', current=None, updated=now()))


if __name__ == '__main__':
    main()
