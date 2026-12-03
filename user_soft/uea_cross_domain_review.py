"""Evaluate frozen UEA pilot checkpoints without accessing official TEST."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from sklearn.svm import SVC

from user_soft import uea_benchmark as benchmark
from user_soft.legacy_infonce import pairwise_cosine_logits
from user_soft.rat_runner import atomic_json
from user_soft.uea_benchmark import SVM_C
from user_soft.uea_data import sha256
from user_soft.uea_report import write_csv


def decoder(dataset, train, valid):
    labels = sorted(set(dataset.train_y))
    if train is None:
        label = max(labels, key=lambda x: np.count_nonzero(dataset.train_y == x))
        predictions = np.full_like(dataset.valid_y, label)
        scores = np.zeros(len(predictions))
        c = None
    else:
        best = -1.
        for value in SVM_C:
            clf = SVC(C=value, gamma='scale').fit(train, dataset.train_y)
            pred = clf.predict(valid)
            score = accuracy_score(dataset.valid_y, pred)
            if score > best:
                c, best, predictions, scores = value, score, pred, clf.decision_function(valid)
    precision, recall, _, support = precision_recall_fscore_support(dataset.valid_y, predictions,
                                                                    labels=labels, zero_division=0)
    metrics = dict(split='VALID', svm_c=c, accuracy=float(accuracy_score(dataset.valid_y, predictions)),
                   balanced_accuracy=float(balanced_accuracy_score(dataset.valid_y, predictions)),
                   macro_f1=float(f1_score(dataset.valid_y, predictions, average='macro', zero_division=0)),
                   auroc=float(roc_auc_score(dataset.valid_y == 'abnormal', -scores)) if len(labels) == 2 else None)
    details = dict(labels=labels, confusion=confusion_matrix(dataset.valid_y, predictions, labels=labels).tolist(),
                   precision=precision.tolist(), recall=recall.tolist(), support=support.tolist())
    return metrics, details


def three_quantiles(values, prefix):
    quantiles = np.quantile(values, [.05, .50, .95])
    return {f'{prefix}_p{label}': float(v) for label, v in zip((5, 50, 95), quantiles)}


def frozen_batch(data, config):
    sampler = benchmark.sampler_for(data, config)
    return sampler.sample(config['anchors'], torch.Generator().manual_seed(9420))


def flat_categories(dataset, data):
    x = dataset.standardized[data.trial_ids]
    same = (x[:, 1:] == x[:, :-1]).all(axis=-1)
    prefix = same.cumprod(axis=1).sum(axis=1)
    suffix = same[:, ::-1].cumprod(axis=1).sum(axis=1)
    starts = np.arange(data.length - 9)
    flat = np.lib.stride_tricks.sliding_window_view(same, 9, axis=1).all(axis=-1)
    border = (starts[None] < prefix[:, None]) | (starts[None] + 10 > data.length - suffix[:, None])
    return np.where(flat, 2, np.where(border, 1, 0)).ravel()


@torch.no_grad()
def probe(data, embeddings, batch, config, temperatures, flat):
    candidates, anchors = batch
    device = data.values.device
    indices = candidates.to(device)
    anchors = anchors.to(device)
    metadata = data.metadata(indices)
    z = torch.as_tensor(embeddings[candidates], device=device)
    reference = benchmark.evaluate_soft(z, metadata, (), mode='time_soft', anchor_indices=anchors,
                                         time_offset=config['delta'], time_sigma=config['sigma'],
                                         temperature=config['temperature'])
    q, mask = reference.Q, reference.candidate_mask
    cos = pairwise_cosine_logits(z, 1., anchor_indices=anchors)
    q_top, top_idx = q.topk(3, dim=1)
    dt = (metadata['time_id'][None] - metadata['time_id'][anchors, None]).abs()
    same = metadata['trial_id'][None] == metadata['trial_id'][anchors, None]
    hq_rows = -(q * q.clamp_min(1e-30).log()).sum(1)
    hq = hq_rows.mean().item()
    overlap_mass = (q * ((dt < 10) & same)).sum(1).mean().item()
    k = len(candidates) - 1
    base = dict(k=k, encoded_windows=len(candidates), hq=hq, q_top_mean=q_top[:, 0].mean().item(),
                q_max=q_top.max().item(), effective_positives=hq_rows.exp().mean().item(),
                q_overlapping_mass=overlap_mass, **three_quantiles(cos[mask].cpu().numpy(), 'cosine'))
    rows = []
    for temperature in temperatures:
        logp = F.log_softmax((cos / temperature).masked_fill(~mask, -torch.inf), dim=1)
        safe_log = logp.masked_fill(~mask, 0.)
        p = logp.exp()
        ce = -(q * safe_log).sum(1).mean().item()
        hp = -(p * safe_log).sum(1).mean().item()
        upper = 1 / (1 + (k - 1) * math.exp(-2 / temperature))
        assert p.max().item() <= upper + 1e-6
        if temperature == config['temperature']:
            assert abs(ce - reference.loss.item()) < 2e-5
        rows.append(dict(eval_tau=temperature, ce=ce, kl=ce-hq, hp=hp, p_upper=upper,
                         p_max=p.max().item(), p_row_max_mean=p.max(1).values.mean().item(),
                         p_on_q_top=p.gather(1, top_idx[:, :1]).mean().item(),
                         p_on_q_top3=p.gather(1, top_idx).sum(1).mean().item(),
                         **{f'logit_{k.removeprefix("cosine_")}': v / temperature
                            for k, v in base.items() if k.startswith('cosine_')}, **base))
    padding = None
    if flat is not None:
        kinds = torch.as_tensor(flat[candidates.numpy()], device=device)
        flat_z = embeddings[flat == 2]
        flat_geometry = dict(mean_cosine=None, flat_to_other_mean=None, flat_resultant=None)
        if len(flat_z) > 1:
            flat_mean = flat_z.mean(axis=0)
            flat_energy = np.dot(flat_mean, flat_mean)
            flat_geometry = dict(mean_cosine=float((len(flat_z) * flat_energy - 1) / (len(flat_z) - 1)),
                                 flat_to_other_mean=float(np.dot(flat_mean, embeddings[flat == 0].mean(0))),
                                 flat_resultant=float(np.linalg.norm(flat_mean)))
        padding = dict(flat_windows=int((flat == 2).sum()), partly_flat_windows=int((flat == 1).sum()),
                       window_count=len(flat), flat_anchor_fraction=(kinds[anchors] == 2).float().mean().item(),
                       partial_anchor_fraction=(kinds[anchors] == 1).float().mean().item(),
                       flat_peak_positive_fraction=(kinds[top_idx[:, 0]] == 2).float().mean().item(),
                       partial_peak_positive_fraction=(kinds[top_idx[:, 0]] == 1).float().mean().item(),
                       q_mass_flat=(q * (kinds == 2)).sum(1).mean().item(),
                       q_mass_partial=(q * (kinds == 1)).sum(1).mean().item(), **flat_geometry)
    return rows, padding


def geometry(z, labels, trial_ids):
    normalized = z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-12)
    centered = z - z.mean(axis=0)
    spectrum = np.linalg.eigvalsh(centered.T @ centered / max(1, len(z)-1))[::-1].clip(min=0)
    mass = spectrum / max(float(spectrum.sum()), 1e-12)
    positive = mass[mass > 0]
    rng = np.random.default_rng(9420)
    left = rng.integers(len(z), size=8192)
    right = (left + rng.integers(1, len(z), size=len(left))) % len(z)
    cos = np.einsum('ij,ij->i', normalized[left], normalized[right])
    trials = trial_ids[left] == trial_ids[right]
    within_class = 0.
    for label in np.unique(labels):
        values = z[labels == label]
        within_class += np.square(values - values.mean(0)).sum()
    total = np.square(centered).sum()
    return dict(resultant_length=float(np.linalg.norm(normalized.mean(axis=0))),
                effective_rank=float(np.exp(-(positive * np.log(positive)).sum())) if len(positive) else 0.,
                participation_ratio=float(1 / np.square(mass).sum()) if len(positive) else 0.,
                within_class_dispersion=float(within_class / len(z)),
                between_class_dispersion=float(max(total-within_class, 0.) / len(z)),
                cosine_intra_trial=float(cos[trials].mean()) if trials.any() else None,
                cosine_inter_trial=float(cos[~trials].mean()), **three_quantiles(cos, 'cosine'),
                **{f'eigenvalue_{i+1}': float(value) for i, value in enumerate(spectrum)})


def lag_curve(windows):
    for lag in range(1, min(80, windows.shape[1]-1) + 1):
        dots = np.einsum('ntc,ntc->nt', windows[:, :-lag], windows[:, lag:])
        yield dict(lag=lag, **three_quantiles(np.median(dots, axis=1), 'cosine'))


def pool(windows, trial_ids, method):
    if method == 'max':
        return windows.max(axis=1)
    if method == 'mean':
        return windows.mean(axis=1)
    segments = np.stack([part.mean(axis=1) for part in np.array_split(windows, 4, axis=1)], axis=1)
    if method == 'shuffled_segments':
        rng = np.random.default_rng(9420)
        orders = np.stack([rng.permutation(4) for _ in range(max(trial_ids) + 1)])[trial_ids]
        segments = np.take_along_axis(segments, orders[..., None], axis=1)
    return segments.reshape(len(windows), -1)


def evaluate_job(root, job, dataset, manifest, checkpoints):
    from user_soft.uea_cross_domain_pilot import checkpoint_path, folder_for

    name, architecture, arm = job
    folder = folder_for(root, job)
    model = benchmark.make_model(architecture, dataset.train.channels, manifest['config']['dim'], dataset.device)
    batches = {key: frozen_batch(getattr(dataset, key), manifest['config']) for key in ('train', 'valid')}
    tables = {name: [] for name in ('loss', 'geometry', 'lag', 'pooling', 'padding', 'checkpoint', 'cost')}
    confusion = {}
    probe_hashes = {part: [hashlib.sha256(a.numpy().tobytes()).hexdigest() for a in b] for part, b in batches.items()}
    flat = {key: flat_categories(dataset, getattr(dataset, key)) if name == 'UWaveGestureLibrary' else None
            for key in batches}
    for stamp in checkpoints:
        path = checkpoint_path(folder, stamp)
        digest = sha256(path)
        if digest != manifest['checkpoints'][str(stamp)]:
            raise ValueError(f'Checkpoint hash mismatch: {path}')
        checkpoint = benchmark._read_checkpoint(path)
        model.load_state_dict(checkpoint['model'])
        del checkpoint
        entry = dict(dataset=name, architecture=architecture, arm=arm, seed=manifest['config']['seed'], step=stamp)
        tables['checkpoint'].append(dict(**entry, sha256=digest, path=path.relative_to(root).as_posix(),
                                         probe_train_hash=':'.join(probe_hashes['train']),
                                         probe_valid_hash=':'.join(probe_hashes['valid'])))
        started = perf_counter()
        encoding_seconds = 0.
        windows, pooled = {}, {}
        for key in batches:
            data = getattr(dataset, key)
            pooled[key], flat_windows, encoding_time = benchmark.encode(model, data, keep_windows=True)
            encoding_seconds += encoding_time
            windows[key] = flat_windows.reshape(len(data.trial_ids), data.length-9, -1)
            labels = getattr(dataset, f'{key}_y')
            rows, padding = probe(data, flat_windows, batches[key], manifest['config'],
                                  (1., .5, .25) if stamp == checkpoints[-1] else (.25,), flat[key])
            tables['loss'] += [dict(**entry, split=key.upper(), **r) for r in rows]
            if padding is not None:
                tables['padding'].append(dict(**entry, split=key.upper(), **padding))
            geom = geometry(flat_windows, np.repeat(labels, data.length-9), data.trials.numpy())
            tables['geometry'].append(dict(**entry, split=key.upper(), level='window', **geom))
            geom = geometry(pooled[key], labels, data.trial_ids)
            tables['geometry'].append(dict(**entry, split=key.upper(), level='max_pool', **geom))
            tables['lag'] += [dict(**entry, split=key.upper(), **r) for r in lag_curve(windows[key])]
            archive = dict(window=flat_windows, pooled=pooled[key], labels=labels, trial_id=data.trial_ids,
                           source_id=data.sources.numpy())
            if flat[key] is not None:
                archive['padding_category'] = flat[key]
            np.savez_compressed(folder / f'{key}_{stamp:05d}.npz', **archive)
        decode_start = perf_counter()
        for method in ('max', 'mean', 'ordered_segments', 'shuffled_segments'):
            features = [pool(windows[key], getattr(dataset, key).trial_ids, method) for key in ('train', 'valid')]
            metrics, details = decoder(dataset, *features)
            tables['pooling'].append(dict(**entry, pool=method, decoder_dim=features[0].shape[1], **metrics))
            confusion[f'{stamp}/{method}'] = details
        time_row = next(row for row in manifest['diagnostic'] if row['step'] == stamp)
        tables['cost'].append(dict(**entry, **{k: v for k, v in time_row.items() if k != 'step'},
                                   eval_seconds=perf_counter()-started, encoding_seconds=encoding_seconds,
                                   decoder_seconds=perf_counter()-decode_start))
        print(f'{name} {architecture} {arm}: VALID diagnostics at {stamp}', flush=True)
    atomic_json(folder / 'VALID_CLASS_METRICS.json', confusion)
    return tables


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def review(root):
    from user_soft.uea_cross_domain_pilot import AUDIT_PATHS, PilotDataset, folder_for, load_train, read
    from user_soft.uea_cross_domain_figures import render_pilot

    torch.set_num_threads(2)
    frozen = read(root / 'EXPERIMENT_MANIFEST.json')
    split_path = root / 'SPLIT_MANIFEST.json'
    if sha256(split_path) != frozen['split_manifest_sha256']:
        raise ValueError('Frozen split changed before evaluation')
    splits = read(split_path)['datasets']
    histories, combined, baselines = [], {}, read_csv(root / 'BASELINE_STATIC.csv')
    for name in splits:
        dataset = PilotDataset(name, splits[name], torch.device('cuda:0'), *load_train(name))
        for architecture in benchmark.ARCHITECTURES:
            paired = [read(folder_for(root, (name, architecture, arm)) / 'manifest.json') for arm in ('hard', 'soft')]
            assert paired[0]['init_sha256'] == paired[1]['init_sha256']
            assert all(a['batch_sha256'] == b['batch_sha256'] for a, b in zip(*(m['diagnostic'] for m in paired)))
            assert all(m['init_sha256'] != m['final_sha256'] for m in paired)
            for arm, manifest in zip(('hard', 'soft'), paired):
                job = (name, architecture, arm)
                tables = evaluate_job(root, job, dataset, manifest, frozen['checkpoints'])
                for key, records in tables.items():
                    combined.setdefault(key, []).extend(records)
                final = benchmark._read_checkpoint(folder_for(root, job) / f'checkpoint_{frozen["config"]["updates"]:05d}.pt')
                histories.extend(dict(dataset=name, architecture=architecture, arm=arm,
                                      step=step, objective_loss=loss) for step, loss in enumerate(final['losses'], 1))
                if arm == 'soft':
                    for row in tables['pooling']:
                        if row['step'] == 0:
                            baselines.append(dict(dataset=name, method=f'Untrained {architecture}', **{
                                k: v for k, v in row.items() if k in ('split','svm_c','accuracy','balanced_accuracy','macro_f1','auroc')},
                                pool=row['pool']))
        del dataset

    filenames = dict(loss='LOSS_DIAGNOSTICS', geometry='GEOMETRY_DIAGNOSTICS', lag='EMBEDDING_LAG_SIMILARITY',
                     pooling='POOLING_COMPARISON', padding='PADDING_DIAGNOSTICS', checkpoint='CHECKPOINT_INVENTORY',
                     cost='COMPUTATIONAL_COST')
    for name, title in filenames.items():
        write_csv(root / f'{title}.csv', combined[name])
    write_csv(root / 'TRAINING_DYNAMICS.csv', histories)
    write_csv(root / 'DOWNSTREAM_RESULTS.csv', [row for row in combined['pooling'] if row['pool'] == 'max'])
    write_csv(root / 'BASELINE_RESULTS.csv', [dict(pool=row.get('pool', 'not_applicable'), **{
        k: v for k, v in row.items() if k != 'pool'}) for row in baselines])
    literature = [dict(row, split='published TEST') for name, folder in AUDIT_PATHS.items()
                  for row in read_csv(folder / 'PUBLISHED_BENCHMARKS.csv') if row['dataset'] == name]
    write_csv(root / 'LITERATURE_BENCHMARKS.csv', literature)
    write_report(root, frozen, splits, combined, baselines)
    render_pilot(root)


def write_report(root, frozen, splits, combined, baselines):
    end = frozen['config']['updates']
    downstream = [row for row in combined['pooling'] if row['pool'] == 'max']
    terminal = [row for row in downstream if row['step'] == end]
    start = [row for row in downstream if row['step'] == 0]
    keys = ('dataset', 'architecture', 'arm')
    ident = lambda row: tuple(row[k] for k in keys)
    lines = ['# UWave and Heartbeat · paired Hard/Soft pilot', '',
             'Seed 42. CNN Offset10 and Transformer, 16D, 10-bin windows, offset 10, σ=2, '
             'temperature 0.25, 512 anchors, full candidate union, Adam 3e-4 and 10,000 updates. '
             'Hard samples one positive from the same Q integrated by Soft. Pairing was verified against the '
             'preflight batch replay at all checkpoints. Official TEST was not opened for pilot evaluation.', '',
             '## Max-pooled VALID decoding', '',
             'All decoders used an RBF SVM with gamma=scale. At each checkpoint the same C grid was '
             'fit on internal TRAIN and ranked by internal VALID accuracy. For Heartbeat, balanced '
             'accuracy and macro-F1 give class-sensitive context for the majority-class baseline.', '',
             '| Dataset | Encoder | Arm | Init accuracy | Final accuracy | Balanced accuracy | Macro-F1 | Best VALID accuracy (step) |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in terminal:
        init = next(v for v in start if ident(v) == ident(row))
        best = max((v for v in downstream if ident(v) == ident(row)), key=lambda v: v['accuracy'])
        lines.append(f'| {row["dataset"]} | {row["architecture"]} | {row["arm"]} | {init["accuracy"]:.1%} | '
                     f'{row["accuracy"]:.1%} | {row["balanced_accuracy"]:.1%} | {row["macro_f1"]:.1%} | '
                     f'{best["accuracy"]:.1%} ({best["step"]:,}) |')
    lines += ['', '## Loss and accuracy', '']
    for row in terminal:
        trace = sorted((v for v in combined['loss'] if ident(v) == ident(row) and v['split'] == 'VALID'
                        and v['eval_tau'] == .25), key=lambda v: v['step'])
        init = next(v for v in start if ident(v) == ident(row))
        final = trace[-1]
        lines.append(f'- {row["dataset"]}, {row["architecture"]}, {row["arm"]}: '
                     f'VALID KL {trace[0]["kl"]:.3f} → {final["kl"]:.3f} nats; accuracy '
                     f'{init["accuracy"]:.1%} → {row["accuracy"]:.1%}; '
                     f'mean P on the maximum-Q candidate {final["p_on_q_top"]:.2%}, '
                     f'theoretical maximum {final["p_upper"]:.2%}, mean Q peak {final["q_top_mean"]:.2%}.')
    endpoint = [r for r in combined['loss'] if r['split'] == 'VALID' and r['step'] == end]
    lines += ['', '| Frozen VALID logits | Mean KL (nats) | Mean theoretical P maximum | Mean P at top Q |',
              '|---|---:|---:|---:|']
    for temp in (1., .5, .25):
        rows = [r for r in endpoint if r['eval_tau'] == temp]
        means = {metric: np.mean([r[metric] for r in rows]) for metric in ('kl', 'p_upper', 'p_on_q_top')}
        lines.append(f'| τ={temp:g} | {means["kl"]:.3f} | {means["p_upper"]:.2%} | {means["p_on_q_top"]:.2%} |')
    lines += ['', 'Effective positive count is mean perplexity exp(H(Q)) across anchors. The probability '
              'bound depends on the fixed probe pool size and normalized-cosine logits. Final rescaling to '
              'temperature 0.50 and 1.00 kept the encoder, anchors and Q fixed.', '', '## Local VALID baselines', '',
              '| Dataset | Baseline | Accuracy | Balanced accuracy | Macro-F1 |', '|---|---|---:|---:|---:|']
    for row in baselines:
        if row.get('pool', 'not_applicable') in ('max', 'not_applicable'):
            lines.append(f'| {row["dataset"]} | {row["method"]} | {float(row["accuracy"]):.1%} | '
                         f'{float(row["balanced_accuracy"]):.1%} | {float(row["macro_f1"]):.1%} |')
    lines += ['', '## Paired effects and pooling', '']
    for name in splits:
        paired = []
        for arch in benchmark.ARCHITECTURES:
            hard, soft = [next(r for r in terminal if ident(r) == (name, arch, arm)) for arm in ('hard', 'soft')]
            paired.append(f'{arch} {100*(soft["accuracy"]-hard["accuracy"]):+.1f} pp')
        lines.append(f'- {name}, final Soft minus Hard accuracy: ' + ', '.join(paired) + '.')
        metric = 'balanced_accuracy' if name == 'Heartbeat' else 'accuracy'
        best_arch = max(benchmark.ARCHITECTURES, key=lambda architecture: np.mean([
            r[metric] for r in terminal if r['dataset'] == name and r['architecture'] == architecture]))
        lines.append(f'- For review, {best_arch} ranks first on mean final VALID {metric.replace("_", " ")} '
                     f'across the two arms. This ranks the architecture for a paired follow-up, if approved.')
        endpoint = [r for r in combined['pooling'] if r['dataset'] == name and r['step'] == end]
        for arch in benchmark.ARCHITECTURES:
            scores = {pool: np.mean([r['accuracy'] for r in endpoint if r['architecture'] == arch and r['pool'] == pool])
                      for pool in ('max', 'mean', 'ordered_segments', 'shuffled_segments')}
            lines.append(f'- {name}, {arch}, mean of the two arms: max {scores["max"]:.1%}, mean '
                         f'{scores["mean"]:.1%}, ordered segments {scores["ordered_segments"]:.1%}, '
                         f'shuffled segments {scores["shuffled_segments"]:.1%}.')
    lines += ['', '## Geometry and temporal controls', '']
    for name in splits:
        initial = [r['cosine_p50'] for r in combined['lag'] if r['dataset'] == name and r['split'] == 'TRAIN'
                   and r['lag'] == 10 and r['step'] == 0]
        trained = [r['cosine_p50'] for r in combined['lag'] if r['dataset'] == name and r['split'] == 'TRAIN'
                   and r['lag'] == 10 and r['step'] == end]
        lines.append(f'- {name}: mean of the per-fit median TRAIN cosines at +10 changes from '
                     f'{np.mean(initial):.3f} to {np.mean(trained):.3f}.')
    lines += ['',
              'Effective ranks, resultants, complete covariance spectra, class dispersion and lag curves are '
              'available for window and trial-pooled representations. PCA views use TRAIN-only bases shared '
              'within an architecture across initialization and endpoints and display VALID points.', '',
              'UWave padding diagnostics use exact flat windows plus windows intersecting an exactly repeated '
              'border. Probabilities of padded positives are masses under the fixed Q probe. Heartbeat archive '
              'frames can represent overlapping audio. No physical frame duration is assigned.', '',
              '## Limits and scientific review', '',
              'All local scores are internal VALID. UWave has a documented shared acquisition session in the '
              'official split and Heartbeat patient separation remains unknown. Published benchmark TEST '
              'accuracies are external references. UWave and Heartbeat also differ from earlier experiments '
              'in dataset and training budget. The temperature effect is isolated only in the frozen-logit diagnostic.', '',
              '[All pilot figures](figures/PILOT_FIGURES.md) · '
              '[Published TEST results and descriptive figures](figures/DATASET_FIGURES.md) · '
              '[Local VALID scores](DOWNSTREAM_RESULTS.csv) · [Local VALID baselines](BASELINE_RESULTS.csv)', '',
              'This is one seed on small VALID splits. Use the paired effects above and rank next candidates '
              'by VALID learning curves and Heartbeat balanced accuracy. A further-seed campaign requires review.', '']
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    (root / 'SAMPLING_AUDIT.md').write_text(
        '# Batch pairing\n\nFull candidate union, 512 anchor slots, same Q and masks. Every fit was checked '
        'against the same SHA-256 chain over canonical candidate indices and anchor positions at each checkpoint. '
        'Hard uses a separate RNG for the sampled positive. Checkpoints retain CPU, CUDA, batch and positive RNG states. '
        'Frozen TRAIN and VALID diagnostic batch hashes are recorded in CHECKPOINT_INVENTORY.csv.\n', encoding='utf-8')
    (root / 'DATASET_AUDIT.md').write_text(
        '# Dataset integrity and split\n\nStratified 80/20 split at seed 42. Trial IDs and file hashes are frozen '
        'in SPLIT_MANIFEST.json. TRAIN and VALID have no shared exact content at model input precision. Prior '
        'integrity audits checked the original official split and found no exact or aligned near-duplicate '
        'series. No official TEST evaluation was performed in this campaign.\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    review(parser.parse_args().root)


if __name__ == '__main__':
    main()
