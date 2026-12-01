"""Summarize completed seed blocks and plot the exact loss on common batches."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/parameter_optimization/sampling/achilles/reduced_delta10_delta20'
MODES = {'time_soft':'Time', 'time_behavior_soft':'Time + Position + Direction',
         'direction_position':'Position + Direction'}
ARMS = {'standard':'#303030', 'reduced':'#007C91'}


def load_curves(path, cells):
    curves = []
    for row in cells.itertuples():
        folder = path / 'fits' / f'seed_{row.seed}' / row.mode / row.architecture / f'delta_{row.delta}' / f'fold_{row.fold}'
        df = pd.read_csv(folder / 'exact_loss.csv')
        curves.append(df.assign(mode=row.mode, architecture=row.architecture, delta=row.delta,
                                seed=row.seed, fold=row.fold))
    return pd.concat(curves, ignore_index=True)


def draw(curves, path, name, x):
    columns = ('cnn', 'transformer')
    figure, axes = plt.subplots(3, 2, figsize=(12.5, 9), layout='constrained', sharey='row')
    curve_data = curves[curves['split']=='valid'].copy()
    if x == 'train_seconds':
        initial = curve_data.loc[curve_data['update']==500].set_index(
            ['seed','fold','mode','architecture','delta','arm'])['train_seconds']
        curve_data = curve_data.join(initial.rename('offset'), on=initial.index.names)
        curve_data['train_seconds'] -= curve_data['offset'].fillna(0)
        curve_data = curve_data[curve_data['update']>=500]
    for row, (mode, label) in enumerate(MODES.items()):
        for col, arch in enumerate(columns):
            ax = axes[row, col]
            subset = curve_data[(curve_data['mode']==mode) & (curve_data['architecture']==arch)]
            for (delta, arm), group in subset.groupby(['delta','arm'], sort=False):
                stats = group.groupby('update').agg(ce_exact=('ce_exact','mean'), seconds=('train_seconds','mean'))
                abscissa = stats.index if x == 'update' else stats['seconds']
                suffix = f' (Δ={delta})' if delta else ''
                name_arm = {'standard':'Standard', 'reduced':'Reduced sampling'}[arm]
                ax.plot(abscissa, stats['ce_exact'], color=ARMS[arm], linestyle='--' if delta==20 else '-',
                        marker='o' if len(stats) <= 5 else None, label=name_arm+suffix)
            ax.set_title(f'{label} | {"CNN" if arch=="cnn" else "Transformer"}', fontsize=10)
            ax.grid(alpha=.18)
            if col == 0:
                ax.set_ylabel('Exact validation cross-entropy')
            ax.set_xlabel('Updates' if x=='update' else 'Training seconds since update 500 (*)')
            ax.legend(frameon=False, fontsize=8)
    if x == 'train_seconds':
        figure.text(.5, .005, '(*) Behavioral standard: terminal checkpoint only, placed at recorded fit time.',
                    ha='center', fontsize=8)
    figure.savefig(path/f'{name}.pdf', bbox_inches='tight')
    figure.savefig(path/f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close(figure)


def report(path, seed):
    comparison = pd.read_csv(path/'fold_comparison.csv')
    cells = comparison[comparison['seed']==seed]
    revised_queue = (path/'campaign_manifest_delta10.json').is_file()
    required = cells[cells['delta']!=20] if revised_queue else cells
    expected = 18 if revised_queue else 30
    if len(required) != expected:
        raise ValueError(f'Seed {seed} has {len(required)}/{expected} completed selected fits')
    if not required.groupby(['mode','architecture','delta'])['fold'].nunique().eq(3).all():
        raise ValueError(f'Incomplete fold coverage for seed {seed}')
    cells = cells[cells.groupby(['mode','architecture','delta'])['fold'].transform('nunique')==3]
    out = path/f'seed_{seed}_report'
    out.mkdir(exist_ok=True)
    curves = load_curves(path, cells)
    curves.to_csv(out/'exact_loss_all_folds.csv', index=False)
    draw(curves, out, 'exact_loss_vs_updates', 'update')
    draw(curves, out, 'exact_loss_vs_time', 'train_seconds')
    summary = cells.drop(columns=['standard_timing_definition']).groupby(
        ['mode','architecture','delta']).mean(numeric_only=True).drop(columns=['seed','fold'])
    summary.to_csv(out/'metriche_medie_tre_split.csv')
    lines = [f'# Achilles, seed {seed}', '',
             'Media dei tre split. Decoder kNN addestrato sul TRAIN, k scelto su VALIDATION, risultati sul TEST.', '',
             '| Condizione | Encoder | Δ | R² congiunto | Errore posizione | Balanced accuracy direzione | Tempo ridotto | Tempo standard (*) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for (mode, arch, delta), row in summary.iterrows():
        def pair(metric, factor=1):
            reduced, standard = row[f'reduced_{metric}']*factor, row[f'standard_{metric}']*factor
            return f'{standard:.2f} → {reduced:.2f}' if pd.notna(standard) else f'{reduced:.2f}'
        time_std = f"{row['standard_train_seconds']:.1f} s" if pd.notna(row['standard_train_seconds']) else '—'
        lines.append(f"| {MODES[mode]} | {arch} | {delta or '—'} | {pair('joint_r2',100)}% | "
                     f"{pair('position_error_cm')} cm | {pair('direction_bacc',100)}% | "
                     f"{row['reduced_seconds']:.1f} s | {time_std} |")
    lines += ['', 'La freccia indica standard → campionato.', '',
              '(*) I tempi storici temporali misurano l’intervallo fra i checkpoint a 500 e 10.000 update. '
              'Per Position + Direction riportano il tempo registrato dal fit originale. Il tempo campionato '
              'misura tutti i 10.000 update e separa diagnostica ed esportazione.', '',
              'Le curve mostrano la CE esatta in validazione su batch fissi. La tabella `exact_loss_all_folds.csv` '
              'include anche TRAIN, entropia di Q e KL esatta. I valori della loss cambiano scala con il target '
              'e con il numero di candidati, quindi il confronto principale è ancora sul medesimo Δ.']
    if revised_queue:
        lines += ['', 'Δ=20 è stato escluso dalla campagna. La tabella conserva i gruppi a Δ=20 '
                  'che avevano già tutti e tre gli split al momento della sospensione.']
    (out/'LEGGIMI.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Seed {seed}: {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path, default=OUTPUT)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    while args.wait:
        logfile = args.path/('campaign_delta10_stdout.log' if (args.path/'campaign_manifest_delta10.json').is_file()
                            else 'campaign_stdout.log')
        if logfile.is_file() and f'SEED {args.seed} COMPLETE' in logfile.read_text(encoding='utf-8'):
            break
        state = args.path/'campaign_state.json'
        if state.is_file() and '"status": "failed"' in state.read_text(encoding='utf-8'):
            raise RuntimeError(f'Campaign failed before seed {args.seed}: {state}')
        time.sleep(5)
    report(args.path, args.seed)


if __name__ == '__main__':
    main()
