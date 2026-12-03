"""Run matched Soft-Time and sampled-positive Hard-Time experiments on two UEA datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.svm import SVC

from codice.figura_2c_trial_safe.run_time_soft import LEARNING_RATE, TimeSoftSampler
from codice.figura_2c_trial_safe.soft_trial_safe import _read_checkpoint, _save_checkpoint, make_model
from user_soft.loss import evaluate_soft
from user_soft.rat_runner import atomic_json
from user_soft.uea_data import DATASETS, InteriorWindows, fit_standardization, load_archive, sha256, split_train


ROOT = Path('results/ai_time_series_benchmarks')
ARCHITECTURES = ('cnn', 'transformer')
OBJECTIVES = ('soft', 'hard')
SEEDS = (42, 43, 44, 45, 46)
SVM_C = (.0001, .001, .01, .1, 1, 10, 100, 1000, 10000)


class PreparedDataset:
    def __init__(self, dataset, root, device):
        self.dataset = dataset
        self.archive = root / 'data' / f'{dataset}.zip'
        self.archive_sha256 = sha256(self.archive)
        self.device = device
        original, labels = load_archive(self.archive, dataset, 'TRAIN')
        self.train_ids, self.valid_ids = split_train(len(original))
        self.test_start = len(original)
        self.center, self.scale, std = fit_standardization(original[self.train_ids])
        normalized = (original - self.center) / self.scale
        self.train = InteriorWindows(normalized[self.train_ids], self.train_ids, device)
        self.valid = InteriorWindows(normalized[self.valid_ids], self.valid_ids, device)
        self.train_y, self.valid_y = labels[self.train_ids], labels[self.valid_ids]
        self.preprocessing = dict(
            constant_channels=int((std <= 1e-8).sum()), min_std=float(std.min()),
            median_std=float(np.median(std)), max_std=float(std.max()),
            raw_min=float(original[self.train_ids].min()), raw_max=float(original[self.train_ids].max()),
        )

    def metadata(self):
        return dict(archive_sha256=self.archive_sha256, train_ids=self.train_ids.tolist(),
                    valid_ids=self.valid_ids.tolist(), test_start=self.test_start,
                    train_windows=len(self.train), valid_windows=len(self.valid),
                    preprocessing=self.preprocessing)

    def test(self):
        values, labels = load_archive(self.archive, self.dataset, 'TEST')
        trial_ids = np.arange(self.test_start, self.test_start + len(values))
        return InteriorWindows((values - self.center) / self.scale, trial_ids, self.device), labels


def objective(model, data, batch, config, positive_rng=None):
    candidates, anchors = (item.to(data.values.device) for item in batch)
    z = model(data.windows(candidates).transpose(1, 2))
    metadata = data.metadata(candidates)
    result = evaluate_soft(z, metadata, (), mode='time_soft', anchor_indices=anchors,
                           time_offset=config['delta'], time_sigma=config['sigma'],
                           temperature=config['temperature'])
    if positive_rng is None:
        return result.loss, result, candidates, anchors, metadata
    positive = torch.multinomial(result.Q.detach(), 1, generator=positive_rng)
    loss = -result.P.gather(1, positive).log().mean()
    return loss, result, candidates, anchors, metadata


def sampler_for(data, config):
    return TimeSoftSampler(data.times, data.trials, config['delta'], config['sigma'])


@torch.no_grad()
def diagnose(model, data, sampler, config):
    rng = torch.Generator().manual_seed(9420)
    batch = sampler.sample(config['anchors'], rng)
    _, result, candidates, anchors, metadata = objective(model, data, batch, config)
    q, p = result.Q, result.P
    hq = -(q * q.clamp_min(1e-30).log()).sum(1).mean().item()
    hp = -(p * p.clamp_min(1e-30).log()).sum(1).mean().item()
    dt = (metadata['time_id'][None, :] - metadata['time_id'][anchors, None]).abs()
    k = len(candidates) - 1
    qmax, q_index = q.max(1)
    ce = result.loss.item()
    return dict(eligible_anchors=len(sampler.eligible), candidates=k, uniform_ce=math.log(k),
                max_possible_p=1 / (1 + (k - 1) * math.exp(-2 / config['temperature'])),
                ce=ce, hq=hq, hp=hp, kl=ce-hq, q_top=qmax.mean().item(),
                p_at_q_top=p.gather(1, q_index[:, None]).mean().item(),
                q_overlapping_mass=(q * (dt < 10)).sum(1).mean().item())


@torch.no_grad()
def encode(model, data, keep_windows=False):
    model.eval()
    started = perf_counter()
    vectors = []
    for batch in torch.arange(len(data), device=data.values.device).split(512):
        embedding = model(data.windows(batch).transpose(1, 2))
        vectors.append(embedding.cpu())
    windows = torch.cat(vectors).numpy()
    if not np.isfinite(windows).all():
        raise ValueError('Nonfinite exported embeddings')
    pooled = windows.reshape(len(data.trial_ids), data.length - 9, -1).max(axis=1)
    return pooled, windows if keep_windows else None, perf_counter() - started


def select_classifier(train, train_y, valid, valid_y):
    scores = [accuracy_score(valid_y, SVC(C=c, gamma='scale').fit(train, train_y).predict(valid))
              for c in SVM_C]
    best = int(np.argmax(scores))
    return SVM_C[best], float(scores[best])


def validation(model, dataset, keep_windows):
    train_z, train_windows, train_sec = encode(model, dataset.train, keep_windows)
    valid_z, valid_windows, valid_sec = encode(model, dataset.valid, keep_windows)
    c, score = select_classifier(train_z, dataset.train_y, valid_z, dataset.valid_y)
    return dict(c=c, accuracy=score, encoding_seconds=train_sec+valid_sec), train_windows, valid_windows


def export_embeddings(path, embeddings, data, labels):
    pooled = embeddings.reshape(len(data.trial_ids), data.length - 9, -1).max(axis=1)
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, embedding=embeddings, source_id=data.sources.numpy(),
                        trial_id=data.trials.numpy(), time_id=data.times.numpy(),
                        pooled=pooled, pooled_trial_id=data.trial_ids, pooled_label=labels)
    temporary.replace(path)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def train_job(dataset, arch, arm, seed, protocol, root, tag, *, pilot):
    data, device = dataset.train, dataset.device
    config = dict(dataset=dataset.dataset, architecture=arch, arm=arm, seed=seed,
                  device=str(device), archive_sha256=dataset.archive_sha256,
                  train_ids=dataset.train_ids.tolist(), torch_version=str(torch.__version__), **protocol)
    folder = root / 'fits' / tag / dataset.dataset / arch / arm / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / 'checkpoint.pt'
    old = _read_checkpoint(checkpoint) if checkpoint.is_file() else None
    if old and old['config'] != config:
        raise ValueError(f'Checkpoint protocol changed at {checkpoint}')
    done = folder / 'manifest.json'
    if done.is_file():
        manifest = json.loads(done.read_text(encoding='utf-8'))
        if not old or old['step'] != config['updates'] or manifest['checkpoint_sha256'] != sha256(checkpoint):
            raise ValueError(f'Incomplete or mismatched completed run in {folder}')
        return manifest

    torch.manual_seed(seed)
    model = make_model(arch, data.channels, config['dim'], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch_rng = torch.Generator().manual_seed(seed)
    positive_rng = torch.Generator(device=device).manual_seed(seed + 50000) if arm == 'hard' else None
    sampler = sampler_for(data, config)
    valid_sampler = sampler_for(dataset.valid, config)
    start, times, history = 0, 0., []
    used_slots, peak, losses = 0, 0, []
    if old:
        start, times, history = old['step'], old['training_seconds'], old['history']
        used_slots, peak, losses = old['used_slots'], old['peak_bytes'], old['losses']
        model.load_state_dict(old['model'])
        optimizer.load_state_dict(old['optimizer'])
        batch_rng.set_state(old['batch_generator_rng'])
        torch.set_rng_state(old['torch_cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(old['torch_cuda_rng'], device)
        if positive_rng is not None:
            positive_rng.set_state(old['positive_rng'])

    interval = config['interval']
    stages = sorted({0, config['updates'], *range(interval, config['updates'], interval)})
    if old:
        stages = [step for step in stages if step > start]
    for end in stages:
        latest = []
        model.train()
        sync(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        tick = perf_counter()
        for _ in range(start, end):
            batch = sampler.sample(config['anchors'], batch_rng)
            loss, _, _, _, _ = objective(model, data, batch, config, positive_rng)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            latest.append(loss.detach())
            used_slots += len(batch[0])
        sync(device)
        times += perf_counter() - tick
        if device.type == 'cuda':
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        if latest:
            losses.extend(torch.stack(latest).cpu().tolist())
            if not np.isfinite(losses[-len(latest):]).all():
                raise FloatingPointError(f'Nonfinite loss before update {end}')
            del loss, latest, _
        model.eval()
        diagnostics = {name: diagnose(model, part, sampler_part, config)
                       for name, part, sampler_part in (('train', data, sampler),
                                                        ('valid', dataset.valid, valid_sampler))}
        if pilot or end == config['updates']:
            valid, train_windows, valid_windows = validation(model, dataset, end == config['updates'])
            diagnostics['validation_svm'] = valid
            if train_windows is not None:
                export_embeddings(folder / 'train.npz', train_windows, data, dataset.train_y)
                export_embeddings(folder / 'valid.npz', valid_windows, dataset.valid, dataset.valid_y)
        history.append(dict(step=end, training_seconds=times,
                            mean_loss=float(np.mean(losses[start:end])) if end > start else None,
                            peak_bytes=peak, **diagnostics))
        _save_checkpoint(checkpoint, dict(
            format='soft_trial_safe_v1', config=config, step=end, model=model.state_dict(),
            optimizer=optimizer.state_dict(), batch_generator_rng=batch_rng.get_state(),
            torch_cpu_rng=torch.get_rng_state(),
            torch_cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
            positive_rng=positive_rng.get_state() if positive_rng is not None else None,
            training_seconds=times, history=history, losses=losses, used_slots=used_slots, peak_bytes=peak))
        print(f'{dataset.dataset} {arch} {arm} seed {seed} {end}/{config["updates"]} '
              f'TRAIN KL={diagnostics["train"]["kl"]:.4f} '
              f'VALID KL={diagnostics["valid"]["kl"]:.4f} train={times:.1f}s', flush=True)
        start = end

    manifest = dict(config=config, training_seconds=times, peak_bytes=peak, diagnostic=history,
                    mean_windows=used_slots / config['updates'], checkpoint_sha256=sha256(checkpoint),
                    batch_rng_sha256=hashlib.sha256(batch_rng.get_state().numpy().tobytes()).hexdigest(),
                    embedding_sha256={part: sha256(folder / f'{part}.npz') for part in ('train', 'valid')})
    atomic_json(done, manifest)
    return manifest


def score_job(dataset, test, test_y, folder, config):
    checkpoint = folder / 'checkpoint.pt'
    fit = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if sha256(checkpoint) != fit['checkpoint_sha256']:
        raise ValueError(f'Checkpoint mismatch: {folder}')
    train_path, valid_path = (folder / f'{part}.npz' for part in ('train', 'valid'))
    if any(sha256(path) != fit['embedding_sha256'][path.stem] for path in (train_path, valid_path)):
        raise ValueError(f'Embedding mismatch: {folder}')
    with np.load(train_path) as saved:
        train_z = saved['pooled']
    with np.load(valid_path) as saved:
        valid_z = saved['pooled']
    c, valid_score = select_classifier(train_z, dataset.train_y, valid_z, dataset.valid_y)
    clf = SVC(C=c, gamma='scale').fit(np.concatenate((train_z, valid_z)),
                                     np.concatenate((dataset.train_y, dataset.valid_y)))
    record = _read_checkpoint(checkpoint)
    model = make_model(config['architecture'], test.channels, config['dim'], dataset.device)
    model.load_state_dict(record['model'])
    test_z, test_windows, inference_seconds = encode(model, test, keep_windows=True)
    predictions = clf.predict(test_z)
    export_embeddings(folder / 'test.npz', test_windows, test, test_y)
    np.savez_compressed(folder / 'predictions.npz', trial_id=test.trial_ids, label=test_y,
                        prediction=predictions)
    score = dict(dataset=dataset.dataset, architecture=config['architecture'], arm=config['arm'],
                 dim=config['dim'], seed=config['seed'], updates=config['updates'], svm_c=c,
                 val_accuracy=valid_score, accuracy=accuracy_score(test_y, predictions),
                 balanced_accuracy=balanced_accuracy_score(test_y, predictions),
                 macro_f1=f1_score(test_y, predictions, average='macro', zero_division=0),
                 training_seconds=fit['training_seconds'], peak_bytes=fit['peak_bytes'],
                 inference_seconds=inference_seconds, mean_windows=fit['mean_windows'])
    atomic_json(folder / 'score.json', score)
    return score


def make_protocol(args):
    return dict(updates=args.updates, interval=min(500, args.updates), dim=16, anchors=512,
                delta=10, sigma=2., temperature=1., pool='complete_candidate_union')


def run(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    protocol = make_protocol(args)
    sealed = args.output / 'campaign_manifest.json'
    selected = args.dataset or tuple(DATASETS)
    rows = []
    status_path = args.output / 'campaign_state.json'
    completed = 0
    if args.phase == 'main':
        frozen = json.loads(sealed.read_text(encoding='utf-8'))
        if frozen['protocol'] != protocol or args.dataset:
            raise ValueError('Campaign main must follow the frozen complete two-dataset protocol')

    for name in selected:
        dataset = PreparedDataset(name, args.output, device)
        atomic_json(args.output / 'data' / f'{name}_train_provenance.json', dataset.metadata())
        for arch in ARCHITECTURES:
            for seed in SEEDS if args.phase == 'main' else (42,):
                for arm in OBJECTIVES if args.phase == 'main' else ('soft',):
                    if args.phase == 'main':
                        atomic_json(status_path, dict(phase='training', completed=completed, total=40,
                                                     current=[name, arch, arm, seed], tag=args.tag))
                    train_job(dataset, arch, arm, seed, protocol, args.output, args.tag,
                              pilot=args.phase != 'main')
                    completed += 1
        del dataset

    if args.phase != 'main':
        return

    # This gate opens TEST only when every required checkpoint exists on disk.
    planned = [(name, arch, arm, seed) for name in DATASETS for arch in ARCHITECTURES
               for arm in OBJECTIVES for seed in SEEDS]
    for name, arch, arm, seed in planned:
        folder = args.output / 'fits' / args.tag / name / arch / arm / f'seed_{seed}'
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['config']['updates'] != protocol['updates'] or sha256(folder / 'checkpoint.pt') != manifest['checkpoint_sha256']:
            raise ValueError(f'Unqualified fit: {folder}')
        if arm == 'hard':
            soft_path = folder.parent.parent / 'soft' / folder.name / 'manifest.json'
            soft = json.loads(soft_path.read_text(encoding='utf-8'))
            if (soft['batch_rng_sha256'] != manifest['batch_rng_sha256']
                    or soft['mean_windows'] != manifest['mean_windows']
                    or soft['diagnostic'][0]['train'] != manifest['diagnostic'][0]['train']):
                raise ValueError(f'Hard/Soft batch or initialization mismatch: {folder}')
    atomic_json(status_path, dict(phase='scoring', completed=40, total=40, tag=args.tag))
    for name in DATASETS:
        dataset = PreparedDataset(name, args.output, device)
        test, labels = dataset.test()
        for _, arch, arm, seed in (item for item in planned if item[0] == name):
            folder = args.output / 'fits' / args.tag / name / arch / arm / f'seed_{seed}'
            config = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['config']
            rows.append(score_job(dataset, test, labels, folder, config))
        del test, dataset
    from user_soft.uea_report import summarize

    summarize(args.output, args.tag, rows)
    atomic_json(status_path, dict(phase='complete', completed=40, scored=len(rows), total=40, tag=args.tag))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('pilot', 'main'))
    parser.add_argument('--tag', required=True)
    parser.add_argument('--updates', type=int, required=True)
    parser.add_argument('--dataset', choices=DATASETS, nargs='+')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('updates must be positive')
    run(args)


if __name__ == '__main__':
    main()
