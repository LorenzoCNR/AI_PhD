"""Aggregate a completed UEA campaign and write its local thesis results."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import product

import numpy as np


METRICS = ('accuracy', 'balanced_accuracy', 'macro_f1', 'training_seconds', 'inference_seconds',
           'peak_bytes', 'mean_windows')


def write_csv(path, rows):
    temporary = path.with_suffix('.partial.csv')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def describe(values):
    q25, q75 = np.quantile(values, [.25, .75])
    return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)),
                median=float(np.median(values)), q25=float(q25), q75=float(q75), iqr=float(q75-q25))


def summarize(root, tag, results):
    from user_soft.uea_benchmark import ARCHITECTURES, DATASETS, OBJECTIVES, SEEDS

    keys = ('dataset', 'architecture', 'arm', 'seed')
    expected = set(product(DATASETS, ARCHITECTURES, OBJECTIVES, SEEDS))
    actual = {tuple(row[key] for key in keys) for row in results}
    if len(results) != len(expected) or actual != expected:
        raise ValueError('Expected every planned job exactly once')
    if not all(np.isfinite(row[metric]) for row in results for metric in METRICS):
        raise ValueError('Encountered nonfinite held-out metric')
    write_csv(root / 'heldout_scores.csv', results)

    groups, across_arms = defaultdict(list), defaultdict(dict)
    for row in results:
        groups[(row['dataset'], row['architecture'], row['arm'], row['dim'])].append(row)
        across_arms[(row['dataset'], row['architecture'], row['dim'], row['seed'])][row['arm']] = row
    summary, runtime, diagnostic = [], [], []
    for (dataset, architecture, arm, dim), group in groups.items():
        identity = dict(dataset=dataset, architecture=architecture, arm=arm, dim=dim, n_seeds=len(group))
        for metric in METRICS:
            aggregate = describe([row[metric] for row in group])
            summary.append(dict(**identity, metric=metric, **aggregate))
        seconds = describe([row['training_seconds'] for row in group])
        runtime.append(dict(**identity, training_mean_seconds=seconds['mean'], training_sd_seconds=seconds['sd'],
                            mean_update_ms=1000*seconds['mean']/group[0]['updates'],
                            mean_peak_mib=float(np.mean([row['peak_bytes'] for row in group])/2**20),
                            mean_encoded_windows=float(np.mean([row['mean_windows'] for row in group])),
                            mean_inference_seconds=float(np.mean([row['inference_seconds'] for row in group]))))
        for row in group:
            folder = root / 'fits' / tag / dataset / architecture / arm / f'seed_{row["seed"]}'
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            for entry in manifest['diagnostic']:
                for split in ('train', 'valid'):
                    diagnostic.append(dict(dataset=dataset, architecture=architecture, arm=arm, dim=dim,
                                           seed=row['seed'], split=split, step=entry['step'],
                                           training_seconds=entry['training_seconds'],
                                           observed_objective=entry['mean_loss'], **entry[split]))
    write_csv(root / 'summary.csv', summary)
    write_csv(root / 'runtime_comparison.csv', runtime)
    write_csv(root / 'training_diagnostics.csv', diagnostic)

    paired, differences = [], defaultdict(list)
    for (dataset, arch, dim, seed), pair in across_arms.items():
        for metric in METRICS:
            hard, soft = pair['hard'][metric], pair['soft'][metric]
            paired.append(dict(dataset=dataset, architecture=arch, dim=dim, seed=seed, metric=metric,
                               soft=soft, hard=hard, soft_minus_hard=soft-hard))
            differences[(dataset, arch, dim, metric)].append(soft-hard)
    write_csv(root / 'paired_comparisons.csv', paired)
    paired_summary = [dict(dataset=dataset, architecture=arch, dim=dim, metric=metric, **describe(values))
                      for (dataset, arch, dim, metric), values in differences.items()]
    write_csv(root / 'paired_summary.csv', paired_summary)

    frozen = json.loads((root / 'campaign_manifest.json').read_text(encoding='utf-8'))
    updates = frozen['protocol']['updates']
    rows = [row for row in summary if row['metric'] == 'accuracy']
    acc = {(row['dataset'], row['architecture'], row['arm']): row for row in rows}
    time_by_arm = {(row['dataset'], row['architecture'], row['arm']): row for row in runtime}
    sections = [
        '# Cross-domain validation results', '',
        f'The 16-dimensional campaign comprised 40 fits with {updates:,} updates each. '
        'Each architecture and dataset used five paired initialization seeds for Soft-Time '
        'and sampled-positive Hard-Time. The official TEST partitions were held back until '
        'all checkpoints were complete and the shared batch streams had been verified.', '',
        '| Dataset | Encoder | Soft accuracy, mean ± SD | Hard accuracy, mean ± SD | Mean paired Soft − Hard | '
        'Soft / Hard training time |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for dataset, arch in product(DATASETS, ARCHITECTURES):
        soft, hard = (acc[dataset, arch, arm] for arm in OBJECTIVES)
        soft_sec, hard_sec = (time_by_arm[dataset, arch, arm]['training_mean_seconds'] for arm in OBJECTIVES)
        delta = 100*(soft['mean']-hard['mean'])
        sections.append(f"| {dataset} | {arch} | {100*soft['mean']:.2f} ± {100*soft['sd']:.2f}% | "
                        f"{100*hard['mean']:.2f} ± {100*hard['sd']:.2f}% | {delta:+.2f} pp | "
                        f"{soft_sec:.1f} / {hard_sec:.1f} s |")
    sections.extend(['', '## Stability across paired seeds', '',
                     '| Dataset | Encoder | Soft median and IQR | Hard median and IQR | '
                     'Seeds favouring Soft / Hard / tied |', '|---|---|---:|---:|---:|'])
    for dataset, arch in product(DATASETS, ARCHITECTURES):
        soft, hard = (acc[dataset, arch, arm] for arm in OBJECTIVES)
        values = np.asarray(differences[dataset, arch, 16, 'accuracy'])
        wins = (sum(values > 1e-12), sum(values < -1e-12), sum(abs(values) <= 1e-12))
        sections.append(f"| {dataset} | {arch} | {100*soft['median']:.2f}% [{100*soft['q25']:.2f}, "
                        f"{100*soft['q75']:.2f}] | {100*hard['median']:.2f}% [{100*hard['q25']:.2f}, "
                        f"{100*hard['q75']:.2f}] | {wins[0]} / {wins[1]} / {wins[2]} |")
    sections.extend(['', 'Balanced accuracy, macro-F1, unrounded per-seed scores, inference time, '
                     'average encoded windows and allocated GPU memory are in the accompanying CSV files.', '',
                     '## Published benchmarks', '',
                     'The original TS2Vec Table 10 reports 92.8% on NATOPS and 68.2% on PEMS-SF. '
                     'The NeurIPS 2024 Segment, Shuffle, and Stitch evaluation reports TS2Vec 92.2%/69.4%, '
                     'SoftCLT 96.7%/68.2%, DSN 96.1%/78.6%, and InfoTS 92.8%/74.0%. '
                     'These rows are taken from the baseline columns before applying their S3 layer. '
                     'They contextualize the 16-dimensional local encoders. The references use different '
                     'representation sizes, architectures and training procedures. The local encoder '
                     'withholds a validation subset from the archive TRAIN partition and uses training-only '
                     'channel standardization. [Sources and protocol checks](LITERATURE_BENCHMARKS.csv)', '',
                     '## Interpretation and limitations', '',
                     'The paired differences characterize explicit averaging over temporal affinities '
                     'versus sampling one positive per anchor from the same Gaussian. Dropout, initial '
                     'weights, anchor streams and denominator candidates are matched by design at '
                     'initialization and across corresponding updates. The objectives share their '
                     'conditional expectation and can still produce different finite-budget estimates. '
                     'The five seeds describe training variability on fixed partitions. Two datasets '
                     'do not support inference about the UEA archive as a whole. Dimensionalities 3 and '
                     '32 were reserved for an optional compactness study.', ''])
    (root / 'THESIS_RESULTS.md').write_text('\n'.join(sections), encoding='utf-8')
    (root / 'REPORT.md').write_text(
        '# Cross-domain benchmark completion report\n\n'
        'Completed the four VALID-only pilots and the 40-job D=16 campaign. The seed 42 '
        'Soft checkpoints were reused under the frozen protocol. The local suite retains all seeds.\n\n'
        'See [methods](THESIS_METHODS.md), [results](THESIS_RESULTS.md), [protocol](EXPERIMENT_PROTOCOL.md), '
        '[data provenance](DATASET_PROVENANCE.md) and [literature](LITERATURE_BENCHMARKS.csv).\n\n'
        'The output tables are `heldout_scores.csv`, `summary.csv`, `paired_comparisons.csv`, '
        '`paired_summary.csv`, `training_diagnostics.csv` and `runtime_comparison.csv`. '
        'Run-level checkpoints, predictions, provenance and window-to-trial mappings are under '
        f'`fits/{tag}/`. PEMS-SF used on-demand window gathering on the RTX 3080. '
        'The optional D=3/32 study remains open.\n', encoding='utf-8')
