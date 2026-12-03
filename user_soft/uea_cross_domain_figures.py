"""Render pilot slides from exported TRAIN/VALID metrics and embeddings."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
from sklearn.decomposition import PCA


BLUE, ORANGE, INK = '#1f5a85', '#b84b26', '#192a38'
MODES = {'hard': ('Hard-Time', BLUE), 'soft': ('Soft-Time', ORANGE)}
DATASETS = {'UWaveGestureLibrary': 'UWAVE', 'Heartbeat': 'HEARTBEAT'}
ARCHITECTURES = {'cnn': 'CNN Offset10', 'transformer': 'Transformer'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def select(rows, **conditions):
    return [r for r in rows if all(r.get(key) == str(value) for key, value in conditions.items())]


def xs_ys(rows, x, y):
    ordered = sorted(rows, key=lambda row: float(row[x]))
    return np.asarray([float(r[x]) for r in ordered]), np.asarray([float(r[y]) for r in ordered])


def save(fig, root, name):
    for extension in ('png', 'pdf'):
        fig.savefig(root / f'{name}.{extension}', dpi=300, facecolor='white')
    plt.close(fig)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#afbcc7')
    ax.grid(axis='y', color='#e5ebf0', linewidth=.7)
    ax.set_axisbelow(True)


def title(fig, dataset, heading, subtitle):
    fig.suptitle(f'{dataset} · {heading}', x=.068, y=.965, ha='left', fontweight='semibold')
    fig.text(.068, .903, subtitle, ha='left', color='#42566a', fontsize=11)


def fit_legend(fig):
    handles = [Line2D([], [], lw=2, color=color, label=label) for label, color in MODES.values()]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.99, .94), ncols=2, frameon=False)


def learning(root, dataset, stem, losses, downstream, history):
    fig, grid = plt.subplots(2, 4, figsize=(14.5, 7.2), sharex=True)
    fig.subplots_adjust(left=.068, right=.965, bottom=.125, top=.80, hspace=.45, wspace=.34)
    title(fig, dataset, 'learning curves', 'Seed 42 · Training objective averaged over 100 updates · Fixed VALID diagnostics')
    fit_legend(fig)
    headings = ('Training objective', 'Complete CE on VALID', 'KL(Q || P) on VALID', 'Accuracy on VALID')
    for row_i, (architecture, network) in enumerate(ARCHITECTURES.items()):
        for arm, (_, color) in MODES.items():
            key = dict(dataset=dataset, architecture=architecture, arm=arm)
            steps, objective = xs_ys(select(history, **key), 'step', 'objective_loss')
            grid[row_i, 0].plot(steps.reshape(-1, 100)[:, -1], objective.reshape(-1, 100).mean(1),
                               color=color, lw=1.5)
            common = select(losses, **key, split='VALID', eval_tau=.25)
            for col, field in ((1, 'ce'), (2, 'kl')):
                grid[row_i, col].plot(*xs_ys(common, 'step', field), color=color, marker='o', ms=3.5, lw=1.8)
            grid[row_i, 3].plot(*xs_ys(select(downstream, **key), 'step', 'accuracy'), color=color,
                               marker='o', ms=3.5, lw=1.8)
        for col, ax in enumerate(grid[row_i]):
            if row_i == 0:
                ax.set_title(headings[col], loc='left', fontsize=12)
            else:
                ax.set_xlabel('Update')
                ax.set_xticks((0, 2500, 5000, 7500, 10000))
                ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            style(ax)
            ax.set_xlim(-175, 10175)
            if col < 3:
                ax.set_ylabel('Nats' if col else f'{network}\nNats')
            else:
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, root, f'{stem}_pilot_learning')


def decoding_metrics(root, dataset, stem, downstream):
    fig, grid = plt.subplots(2, 2, figsize=(12.8, 6.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.98, bottom=.12, top=.79, wspace=.12, hspace=.4)
    title(fig, dataset, 'downstream metrics', 'Internal VALID · 16D max pooling · SVM-RBF')
    fit_legend(fig)
    lines = {'accuracy': ('Accuracy', '-'), 'balanced_accuracy': ('Balanced accuracy', '--'),
             'macro_f1': ('Macro-F1', ':')}
    for ax, (architecture, arm) in zip(grid.flat, ((a, b) for a in ARCHITECTURES for b in MODES)):
        rows = select(downstream, dataset=dataset, architecture=architecture, arm=arm)
        for metric, (label, linestyle) in lines.items():
            ax.plot(*xs_ys(rows, 'step', metric), color=MODES[arm][1], ls=linestyle, lw=2,
                    marker='o', ms=3, label=label)
        ax.set_title(f'{ARCHITECTURES[architecture]} · {MODES[arm][0]}', loc='left', fontsize=13)
        ax.set_xticks((0, 2500, 5000, 7500, 10000))
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1.03)
        style(ax)
    grid[0, 0].legend(frameon=False, loc='lower right', fontsize=9)
    fig.supxlabel('Update', y=.03)
    save(fig, root, f'{stem}_pilot_downstream_metrics')


def read_latent(campaign, name, architecture, arm, split, step):
    path = campaign / 'fits' / name / architecture / arm / 'seed_42' / f'{split}_{step:05d}.npz'
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def latent(root, campaign, dataset, stem, end):
    fig, grid = plt.subplots(2, 3, figsize=(13.6, 8.0))
    fig.subplots_adjust(left=.09, right=.98, bottom=.145, top=.80, wspace=.27, hspace=.39)
    title(fig, dataset, 'latent representations',
          'VALID trial embeddings · Max pooled · One TRAIN-fitted PCA basis per encoder')
    conditions = [('hard', 0, 'Initialization'), ('hard', end, 'Hard-Time'), ('soft', end, 'Soft-Time')]
    for row, (arch, label) in enumerate(ARCHITECTURES.items()):
        trains = [read_latent(campaign, dataset, arch, arm, 'train', step) for arm, step, _ in conditions]
        valids = [read_latent(campaign, dataset, arch, arm, 'valid', step) for arm, step, _ in conditions]
        assert all(np.array_equal(item['trial_id'], valids[0]['trial_id']) for item in valids)
        pca = PCA(n_components=2).fit(np.concatenate([item['pooled'] for item in trains]))
        views = [pca.transform(item['pooled']) for item in valids]
        joined = np.concatenate(views)
        low, high = joined.min(0), joined.max(0)
        margin = .08 * (high - low)
        labels = valids[0]['labels']
        classes = sorted(set(labels))
        palette = matplotlib.colormaps['tab10'](np.arange(len(classes)))
        for col, (ax, view) in enumerate(zip(grid[row], views)):
            for cls, color in zip(classes, palette):
                points = view[labels == cls]
                ax.scatter(points[:, 0], points[:, 1], c=[color], s=28, alpha=.86, linewidth=.4,
                           edgecolors='white', label=f'Gesture {int(float(cls))}' if stem == 'UWAVE' else cls.capitalize())
            ax.set_xlim(low[0]-margin[0], high[0]+margin[0])
            ax.set_ylim(low[1]-margin[1], high[1]+margin[1])
            ax.set_title(f'{label} · {conditions[col][2]}', fontsize=12, loc='left')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            style(ax)
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=len(labels), loc='lower center', bbox_to_anchor=(.52, .03))
    save(fig, root, f'{stem}_pilot_latent')


def comparison(root, dataset, stem, end, rows, baselines):
    label_for = {'Majority': 'Majority', 'Raw SVM': 'Raw SVM-RBF', 'PCA16 SVM': 'PCA16 + SVM-RBF',
                 'Untrained cnn': 'Untrained CNN', 'Untrained transformer': 'Untrained Transformer'}
    baseline = [r for r in select(baselines, dataset=dataset) if r['pool'] in ('max', 'not_applicable')]
    labels = [label_for[row['method']] for row in baseline]
    trained = select(rows, dataset=dataset, step=end)
    labels.extend(f'{ARCHITECTURES[r["architecture"]]} · {MODES[r["arm"]][0]}' for r in trained)
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    fig.subplots_adjust(left=.23, right=.96, bottom=.13, top=.78)
    title(fig, dataset, 'pilot and baselines', 'Internal VALID · Initialization and 10,000 updates · Seed 42')
    for offset, (field, name, color, marker) in zip((-.19, 0, .19), (
            ('accuracy','Accuracy',BLUE,'o'), ('balanced_accuracy','Balanced accuracy',ORANGE,'s'),
            ('macro_f1','Macro-F1','#007d6c','D'))):
        y = np.arange(len(labels)) + offset
        ax.scatter([float(r[field]) for r in baseline + trained], y, color=color, marker=marker, s=35, label=name)
    ax.axhline(len(baseline) - .5, color='#afbcc7', linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_xlabel('Score on VALID (%)')
    ax.set_xlim(-.02, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc='upper right', bbox_to_anchor=(1, 1.12), frameon=False, ncols=3, fontsize=10)
    style(ax)
    save(fig, root, f'{stem}_pilot_comparison_VALID')


def uwave_trajectories(root, campaign, end):
    dataset = 'UWaveGestureLibrary'
    fig, grid = plt.subplots(2, 4, figsize=(14.0, 7.0))
    fig.subplots_adjust(left=.067, right=.99, top=.81, bottom=.14, wspace=.23, hspace=.38)
    title(fig, dataset, 'latent gesture trajectories',
          'One VALID trial per class · Final Soft-Time CNN · TRAIN-fitted PCA')
    train = read_latent(campaign, dataset, 'cnn', 'soft', 'train', end)
    valid = read_latent(campaign, dataset, 'cnn', 'soft', 'valid', end)
    pca = PCA(2).fit(train['window'])
    view = pca.transform(valid['window']).reshape(len(valid['trial_id']), -1, 2)
    for cls, ax in enumerate(grid.flat, 1):
        trial = int(np.flatnonzero(valid['labels'] == f'{cls}.0')[0])
        xy = view[trial]
        ax.plot(*xy.T, color=BLUE, lw=1.3, alpha=.72)
        ax.scatter(*xy[0], color=ORANGE, s=30, zorder=3)
        ax.scatter(*xy[-1], color=INK, s=30, marker='s', zorder=3)
        ax.set_title(f'Gesture {cls}', loc='left', fontsize=12)
        style(ax)
    fig.supxlabel('PC1', y=.055)
    fig.supylabel('PC2', x=.016, y=.49)
    fig.legend(handles=[Line2D([], [], color=ORANGE, ls='', marker='o', label='First window'),
                        Line2D([], [], color=INK, ls='', marker='s', label='Last window')],
               loc='upper right', bbox_to_anchor=(.99, .92), ncols=2, frameon=False)
    save(fig, root, 'UWAVE_pilot_latent_trajectories')


def controls(root, dataset, stem, end, geometry, lags, pooling, costs, input_lag):
    fig, grid = plt.subplots(2, 3, figsize=(14.8, 8.1))
    fig.subplots_adjust(left=.07, right=.98, top=.80, bottom=.11, wspace=.36, hspace=.47)
    title(fig, dataset, 'representation and cost diagnostics', 'Seed 42 · Window geometry and paired training cost')
    fit_legend(fig)
    rank, resultant, lag, order, cost, memory = list(grid.flat)
    for row in select(costs, dataset=dataset, step=end):
        arch, arm = row['architecture'], row['arm']
        color = MODES[arm][1]
        style_line = '-' if arch == 'cnn' else '--'
        query = dict(dataset=dataset, architecture=arch, arm=arm)
        g = select(geometry, **query, split='VALID', level='window')
        rank.plot(*xs_ys(g, 'step', 'effective_rank'), color=color, ls=style_line)
        resultant.plot(*xs_ys(g, 'step', 'resultant_length'), color=color, ls=style_line)
        lag.plot(*xs_ys(select(lags, **query, split='TRAIN', step=end), 'lag', 'cosine_p50'),
                 color=color, ls=style_line)
    prior = select(input_lag, dataset=dataset, variant='active_demeaned_window')
    lag.plot(*xs_ys(prior, 'lag', 'p50'), color='#757d88', lw=1.5, label='Input, official TRAIN')
    lag.axvline(10, color='#42566a', ls=':', lw=1)
    lag.legend(frameon=False, loc='upper right', fontsize=8)
    labels = ['Max', 'Mean', 'Ordered', 'Permuted']
    for x, method in enumerate(('max', 'mean', 'ordered_segments', 'shuffled_segments')):
        for arm, (_, color) in MODES.items():
            offset = -.11 if arm == 'hard' else .11
            data = select(pooling, dataset=dataset, step=end, pool=method, arm=arm)
            order.scatter(np.full(len(data), x + offset), [float(r['accuracy']) for r in data], c=color, s=24)
    for index, row in enumerate(select(costs, dataset=dataset, step=end)):
        color = MODES[row['arm']][1]
        cost.bar(index, float(row['training_seconds']), color=color)
        by_job = select(costs, dataset=dataset, architecture=row['architecture'], arm=row['arm'])
        memory.bar(index, max(float(r['peak_allocated_bytes']) for r in by_job) / 2**20, color=color)
    for ax in (cost, memory):
        ax.set_xticks([.5, 2.5], ['CNN', 'Transformer'])
    order.set_xticks(np.arange(len(labels)), labels)
    order.yaxis.set_major_formatter(PercentFormatter(1))
    for ax, name, ylabel, xlabel in (
            (rank, 'Effective rank on VALID', 'Effective dimensions', 'Update'),
            (resultant, 'Resultant length on VALID', 'Resultant length', 'Update'),
            (lag, 'Temporal similarity on TRAIN', 'Median cosine', 'Lag (bins)'),
            (order, 'Pooling comparison', 'Accuracy on VALID', ''),
            (cost, 'Training time', 'Seconds', ''),
            (memory, 'Peak GPU allocation', 'MiB', '')):
        ax.set_title(name, loc='left', fontsize=12)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        style(ax)
    rank.legend(handles=[Line2D([], [], ls='-', color=INK, label='CNN'),
                         Line2D([], [], ls='--', color=INK, label='Transformer')], frameon=False, fontsize=9)
    save(fig, root, f'{stem}_pilot_controls')


def render_pilot(campaign: Path):
    from user_soft.uea_cross_domain_pilot import AUDIT_PATHS

    root = campaign / 'figures'
    root.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'figure.titlesize': 19,
                         'text.color': INK, 'axes.titlecolor': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42})
    config = json.loads((campaign / 'EXPERIMENT_MANIFEST.json').read_text(encoding='utf-8'))
    end = config['config']['updates']
    keys = ('LOSS_DIAGNOSTICS', 'DOWNSTREAM_RESULTS', 'TRAINING_DYNAMICS', 'BASELINE_RESULTS',
            'GEOMETRY_DIAGNOSTICS', 'EMBEDDING_LAG_SIMILARITY', 'POOLING_COMPARISON', 'COMPUTATIONAL_COST')
    loss, downstream, history, baselines, geometry, lags, pooling, costs = [read(campaign / f'{key}.csv') for key in keys]
    for dataset, stem in DATASETS.items():
        learning(root, dataset, stem, loss, downstream, history)
        decoding_metrics(root, dataset, stem, downstream)
        latent(root, campaign, dataset, stem, end)
        comparison(root, dataset, stem, end, downstream, baselines)
        controls(root, dataset, stem, end, geometry, lags, pooling, costs,
                 read(AUDIT_PATHS[dataset] / 'TRAIN_WINDOW_LAG.csv'))
    uwave_trajectories(root, campaign, end)
    lines = ['# UWave and Heartbeat pilot figures', '',
             '[Scientific report](../REPORT.md) · [Dataset figures and published TEST benchmarks](DATASET_FIGURES.md)', '',
             'The controlled pilot uses local VALID scores. The published TEST references are shown separately.', '',
             '| Figure | UWave PNG | UWave PDF | Heartbeat PNG | Heartbeat PDF |', '|---|---|---|---|---|']
    for label, suffix in [('Learning curves', 'learning'), ('Downstream metrics', 'downstream_metrics'),
                          ('Initial and final latent space', 'latent'), ('Pilot and baselines on VALID', 'comparison_VALID'),
                          ('Representation and cost', 'controls')]:
        files = [f'[{ext.upper()}]({stem}_pilot_{suffix}.{ext})' for stem in DATASETS.values() for ext in ('png','pdf')]
        lines.append('| ' + ' | '.join((label, *files)) + ' |')
    lines.extend(('', 'Individual UWave gesture trajectories · [PNG](UWAVE_pilot_latent_trajectories.png) '
                  '· [PDF](UWAVE_pilot_latent_trajectories.pdf)', ''))
    (root / 'PILOT_FIGURES.md').write_text('\n'.join(lines), encoding='utf-8')
