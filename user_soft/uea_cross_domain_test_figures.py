"""Render two tables and two slide figures for the official UEA TEST results."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from user_soft.uea_cross_domain_figures import ARCHITECTURES, DATASETS, INK, MODES, save
from user_soft.uea_cross_domain_test import BASELINES, LITERATURE


GRAY = '#526575'
PURPLE = '#68518e'
RULE = '#e0e7ed'
TINT = '#f2f6f9'
METRICS = {'accuracy': 'Accuracy', 'balanced_accuracy': 'Bal. acc.', 'macro_f1': 'Macro-F1', 'auroc': 'AUROC'}
BASELINE_LABELS = {'Majority': 'Majority', 'Raw SVM': 'Raw SVM', 'PCA16 SVM': 'PCA16 + SVM'}
SOURCES = ('Published TEST: Segment, Shuffle, and Stitch (NeurIPS 2024), Table A2; '
           'TS2Vec (AAAI 2022), Table 10. Training protocols differ.')


def local_rows(scores):
    indexed = {(r['architecture'], r['method'], r['pool']): r for r in scores}
    rows = []
    for arch, name in ARCHITECTURES.items():
        for arm in ('untrained', 'hard', 'soft'):
            mode, color = ('Untrained', GRAY) if arm == 'untrained' else MODES[arm]
            rows.append((f'{name} / {mode}', color,
                         indexed[arch, arm, 'mean'], indexed[arch, arm, 'ordered_segments']))
    return rows + [(BASELINE_LABELS[method], GRAY, indexed[None, method, None], None) for method in BASELINES]


def literature_rows(rows):
    table = next(r for r in rows if r['source'] == 'NeurIPS_2024_Table_A2')
    original = next(r for r in rows if r['source'] == 'TS2Vec_original_Table_10')
    return [(method, float(table[method]), float(table[f'{method}_S3'])) for method in LITERATURE] + [
        ('TS2Vec (original paper)', float(original['TS2Vec']), None)]


def heading(fig, dataset, description, subtitle):
    fig.text(.055, .947, f'{dataset}  |  Official TEST', color=INK, fontsize=25, fontweight='semibold', va='top')
    fig.text(.055, .874, f'{description}  /  {subtitle}', color=GRAY, fontsize=12, va='top')


def pct(value):
    return f'{value:.1%}'


def render_table(out, dataset, stem, local, literature, test_count):
    fig = plt.figure(figsize=(14, 7.875), facecolor='white')
    heading(fig, dataset, 'Trial-level decoding', f'{test_count} test series; frozen encoders; seed 42')
    metrics = list(METRICS) if dataset == 'Heartbeat' else list(METRICS)[:3]
    ax = fig.add_axes((.055, .25, .89, .54))
    ax.set_axis_off()
    cols = np.linspace(.31, .974, len(metrics) * 2)
    left, right = np.split(cols, 2)
    ax.text(.013, .883, 'Local model', fontsize=13, weight='bold', color=INK, va='center')
    ax.text(left.mean(), .99, 'Mean pooling (16D)', ha='center', color=INK, weight='bold', fontsize=13)
    ax.text(right.mean(), .99, 'Ordered pooling (64D)', ha='center', color=INK, weight='bold', fontsize=13)
    for column, metric in zip(cols, metrics * 2):
        ax.text(column, .883, METRICS[metric], color=GRAY, fontsize=11, ha='center', va='center')
    for line, (label, color, mean, ordered) in enumerate(local):
        y = .783 - line * .087
        if line % 2 == 0:
            ax.axhspan(y-.041, y+.041, color=TINT, zorder=-1, lw=0)
        ax.text(.013, y, label, fontsize=12, color=color, va='center')
        for values, positions in ((mean, left), (ordered, right)):
            for column, metric in zip(positions, metrics):
                ax.text(column, y, pct(values[metric]) if values is not None else '-', ha='center', va='center',
                        color=INK if values is not None else GRAY, fontsize=11.5)
    ax.axhline(.837, color=RULE, lw=1.2)
    ax.axhline(.302, color=RULE, lw=1.2)
    ax.axvline((left[-1] + right[0])/2, .07, .94, color=RULE, lw=1.0)
    ax.set(xlim=(0, 1), ylim=(0, 1))

    fig.text(.055, .220, 'Published TEST accuracy', fontsize=13, color=INK, weight='bold')
    for column, (method, plain, s3) in zip(np.linspace(.06, .79, len(literature)), literature):
        fig.text(column, .181, method, fontsize=12, color=INK, weight='semibold')
        fig.text(column, .144, pct(plain) if s3 is None else f'{pct(plain)}   /   {pct(s3)} + S3',
                 color=PURPLE, fontsize=12)
    fig.text(.055, .079, 'Baselines use no embedding pooling. SVM settings from VALID; decoders fit on TRAIN + VALID.',
             color=GRAY, fontsize=9.5)
    fig.text(.055, .052, SOURCES, color=GRAY, fontsize=9.5)
    save(fig, out, f'{stem}_TEST_table')


def axis(ax, labels, title):
    ax.set_yticks(range(len(labels)), labels, fontsize=11.5, color=INK)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set(xlim=(0, 1.025), xticks=np.linspace(0, 1, 6), xlabel='TEST accuracy')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title, fontsize=15, color=INK, loc='left', pad=12, fontweight='semibold')
    ax.tick_params(axis='y', length=0, pad=8)
    ax.tick_params(axis='x', colors=GRAY, labelsize=10)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.spines['bottom'].set_color(RULE)
    ax.grid(axis='x', color=RULE, linewidth=.8)
    ax.set_axisbelow(True)


def marker(ax, x, y, color, symbol, filled=True):
    ax.plot(x, y, marker=symbol, ms=8, linestyle='none', markeredgecolor=color,
            markeredgewidth=1.4, markerfacecolor=color if filled else 'white', zorder=3)


def legend(ax, color, entries):
    handles = [Line2D([], [], linestyle='none', marker=shape, markeredgecolor=color,
                      markerfacecolor=color if filled else 'white', markeredgewidth=1.4, label=label, ms=7)
               for label, shape, filled in entries]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(-.01, -.235), frameon=False,
              ncols=len(handles), fontsize=10, handletextpad=.3, columnspacing=.9)


def render_figure(out, dataset, stem, local, literature, test_count):
    fig = plt.figure(figsize=(14, 7.875), facecolor='white')
    heading(fig, dataset, 'Accuracy comparison', f'{test_count} test series; trial-level decoding')
    left = fig.add_axes((.22, .245, .33, .515))
    right = fig.add_axes((.715, .245, .237, .515))
    axis(left, [r[0] for r in local], 'Local evaluation')
    left.axhline(5.5, color=RULE, lw=1.1)
    for i, (_, color, mean, ordered) in enumerate(local):
        x = mean['accuracy']
        if ordered is None:
            marker(left, x, i, color, 'D')
            continue
        other = ordered['accuracy']
        left.plot([x, other], [i-.105, i+.105], color=color, alpha=.5, linewidth=1.3)
        marker(left, x, i-.105, color, 'o')
        marker(left, other, i+.105, color, 's', filled=False)
    legend(left, GRAY, (('Mean 16D', 'o', True), ('Ordered 64D', 's', False), ('Baseline', 'D', True)))

    axis(right, [r[0] for r in literature], 'Published benchmarks')
    right.axhline(3.5, color=RULE, lw=1.1)
    for i, (_, plain, s3) in enumerate(literature):
        if s3 is None:
            marker(right, plain, i, PURPLE, 'o')
            continue
        right.plot([plain, s3], [i-.065, i+.065], color=PURPLE, alpha=.5, linewidth=1.3)
        marker(right, plain, i-.065, PURPLE, 'o')
        marker(right, s3, i+.065, PURPLE, 's', filled=False)
    legend(right, PURPLE, (('Without S3', 'o', True), ('With S3', 's', False)))
    fig.text(.055, .079, 'Local scores: seed 42, checkpoint at 10,000 updates; decoders fit on TRAIN + VALID.',
             color=GRAY, fontsize=9.5)
    fig.text(.055, .052, SOURCES, color=GRAY, fontsize=9.5)
    save(fig, out, f'{stem}_TEST_comparison')


def render(out, scores, literature):
    for dataset, stem in DATASETS.items():
        local = local_rows([r for r in scores if r['dataset'] == dataset])
        published = literature_rows([r for r in literature if r['dataset'] == dataset])
        count = local[0][2]['test_count']
        render_table(out, dataset, stem, local, published, count)
        render_figure(out, dataset, stem, local, published, count)
