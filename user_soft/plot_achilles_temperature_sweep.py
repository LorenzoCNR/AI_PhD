"""Render the saved real-label Achilles temperature grid and frozen-logit probes."""

from __future__ import annotations

import csv
import json
from itertools import product
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import numpy as np

from .compare_achilles_temperature_to_cebra import CEBRA, RESULTS, native_history, read_archive
from .plot_achilles_temperature_comparison import longitude_latitude
from .temperature_grid_achilles_runner import (
    ARCHITECTURES, EMBEDDING_TEMPERATURES, METADATA_TEMPERATURES, OUTPUT, ROOT,
    SEED, UPDATES, cell_id, sha256,
)


TARGET = 'position_direction'
EMBED_TEMPS = sorted(EMBEDDING_TEMPERATURES)
TARGET_TEMPS = sorted(METADATA_TEMPERATURES)
OUT = RESULTS / 'grafici_train' / 'temperatura_position_direction'
TIME_PROBE = (ROOT / 'results/figura_2/fig2d/output/metriche/time_soft_10seed/run_001/'
              'diagnostics_seed_42/embedding_temperature_posthoc.csv')
INK = '#182b3b'
MUTED = '#4d6170'
BLUE = '#23658a'
ORANGE = '#b44f2d'
GREEN = '#17786d'
ARCH_COLOR = dict(cnn=BLUE, transformer=ORANGE)
ARCH_LABEL = dict(cnn='CNN', transformer='Transformer')
TEMP_COLOR = dict(zip(EMBED_TEMPS, (BLUE, GREEN, ORANGE), strict=True))
PALETTES = ((0, 'Sinistra', 'cool'), (1, 'Destra', 'viridis'))
POSITION_SCALE = Normalize(0, 1.6)


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def number(value, decimals=None):
    return (f'{value:g}' if decimals is None else f'{value:.{decimals}f}').replace('.', ',')


def percent(value, decimals=1):
    return f'{number(value * 100, decimals)}%'


def source_runs():
    saved = json.loads((OUTPUT / 'GRID_STATE.json').read_text(encoding='utf-8'))['records']
    geometry = {
        (r['architecture'], float(r['embedding_temperature']), float(r['metadata_temperature'])): r
        for r in rows(RESULTS / 'SPARSITY_BY_TEMPERATURE.csv')
        if r['target'] == TARGET and r['split'] == 'train' and r['support'] == 'strict_trial_interior'
        and r['shuffle'] == 'False' and r['training_target'] == 'original' and int(r['seed']) == SEED
    }
    validation = {
        (r['architecture'], float(r['embedding_temperature']), float(r['metadata_temperature'])): r
        for r in rows(RESULTS / 'RESULTS_LONG.csv')
        if r['target'] == TARGET and r['split'] == 'valid' and r['shuffle'] == 'False' and int(r['seed']) == SEED
    }
    runs = {}
    reference = None
    for key in product(ARCHITECTURES, EMBED_TEMPS, TARGET_TEMPS):
        arch, tau, target_tau = key
        identifier = cell_id(dict(subject='achilles', target=TARGET, architecture=arch, shuffle=False,
                                  embedding_temperature=tau, metadata_temperature=target_tau))
        folder = OUTPUT / identifier
        hashes = saved[identifier]['artifact_hashes']
        for name in ('train_embedding.npz', 'training_history.csv'):
            if sha256(folder / name) != hashes[name]:
                raise ValueError(f'Checksum mismatch: {folder / name}')
        data = read_archive(folder / 'train_embedding.npz')
        mask = data['valid_mask']
        metadata = {k: data[k][mask].ravel() for k in ('source_id', 'trial_id', 'time_id', 'position', 'direction')}
        if reference is None:
            reference = metadata
        if any(not np.array_equal(values, reference[k]) for k, values in metadata.items()):
            raise ValueError(f'Embedded windows are not aligned: {folder}')
        embedding = data['embedding_unit'][mask]
        if embedding.shape != (int(geometry[key]['n']), 3):
            raise ValueError(f'Unexpected embedding size: {folder}')
        np.testing.assert_allclose(np.linalg.norm(embedding, axis=1), 1, atol=1e-5)
        runs[key] = (embedding, geometry[key], validation[key], native_history(folder))
    return runs, reference


def heading(fig, title, detail, detail_y=.903):
    fig.text(.055, .958, title, fontsize=22, color=INK, fontweight='semibold', va='top')
    fig.text(.055, detail_y, detail, fontsize=11, color=MUTED, va='top')


def save(fig, name):
    temporary = OUT / f'{name}.partial.png'
    fig.savefig(temporary, dpi=220, facecolor='white')
    temporary.replace(OUT / f'{name}.png')
    plt.close(fig)


def curve_style(ax, grid_axis='both'):
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#aab7bf')
    ax.tick_params(labelsize=9, colors=INK)
    ax.grid(axis=grid_axis, lw=.7, color='#e2e8ec')
    ax.set_axisbelow(True)


def draw_sphere(ax, embedding, metadata):
    longitude_latitude(ax)
    ax.view_init(elev=22, azim=38)
    ax.set_box_aspect((1, 1, 1), zoom=1.30)
    for value, _, cmap in PALETTES:
        select = metadata['direction'] == value
        ax.scatter(*embedding[select].T, c=metadata['position'][select], norm=POSITION_SCALE, cmap=cmap,
                   s=2.5, alpha=.68, linewidths=0, depthshade=False)


def add_position_scales(fig, locations, y, width):
    for x, (_, direction, cmap) in zip(locations, PALETTES, strict=True):
        cax = fig.add_axes((x, y, width, .012))
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=POSITION_SCALE, cmap=cmap), cax=cax,
                           orientation='horizontal', ticks=(0, .5, 1, 1.5))
        bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value)))
        bar.ax.tick_params(labelsize=9, length=2)
        bar.set_label(f'{direction} · posizione (m)', fontsize=10)


def embedding_grid(runs, metadata, arch):
    fig, grid = plt.subplots(3, 3, figsize=(12.8, 11.6), subplot_kw=dict(projection='3d'))
    heading(fig, f'Achille | Soft {ARCH_LABEL[arch]}',
            'Position + Direction, etichette vere · sfere su 6.642 bin TRAIN · decoding sui trial VALID · seed 42')
    fig.subplots_adjust(left=.095, right=.965, bottom=.155, top=.818, wspace=.04, hspace=.32)
    for col, tau in enumerate(EMBED_TEMPS):
        bounds = grid[0, col].get_position()
        fig.text(bounds.x0 + bounds.width/2, .837, rf'$\tau_{{\rm emb}}$ = {number(tau)}',
                 color=INK, fontsize=14, fontweight='semibold', ha='center')
    for row, target_tau in enumerate(TARGET_TEMPS):
        bounds = grid[row, 0].get_position()
        fig.text(.057, bounds.y0 + bounds.height/2, rf'$\tau_{{\rm target}}$ = {number(target_tau)}',
                 color=INK, fontsize=13, rotation=90, ha='center', va='center')
        for col, tau in enumerate(EMBED_TEMPS):
            ax = grid[row, col]
            embedding, geometry, valid, _ = runs[arch, tau, target_tau]
            draw_sphere(ax, embedding, metadata)
            occupancy = percent(float(geometry['equal_area_occupancy_fraction']))
            radius = number(float(geometry['cap95_deg']), 0)
            r2 = number(float(valid['position_r2']), 3)
            bacc = percent(float(valid['direction_balanced_accuracy']))
            ax.text2D(.5, -.042, f'Celle {occupancy}  ·  Raggio 95% {radius}°\n'
                                f'R² pos. {r2}  ·  Acc. bil. verso {bacc}',
                      transform=ax.transAxes, color=INK, fontsize=10, ha='center', va='top', linespacing=1.45)
    add_position_scales(fig, (.315, .565), .045, .195)
    save(fig, f'EMBEDDING_{arch.upper()}')


def cebra_reference(metadata):
    data = read_archive(CEBRA / 'position_direction' / 'train_embedding.npz')
    ids = metadata['source_id']
    indices = np.searchsorted(data['source_id'], ids)
    for key in ('source_id', 'trial_id', 'time_id', 'position', 'direction'):
        np.testing.assert_array_equal(data.get(f'true_{key}', data.get(key))[indices].ravel(), metadata[key])
    comparison = next(r for r in rows(RESULTS / 'CEBRA_TRAIN_GEOMETRY_COMPARISON.csv')
                      if r['method'] == 'CEBRA' and r['target'] == TARGET and r['training_condition'] == 'standard'
                      and r['support'] == 'strict_trial_interior')
    fig = plt.figure(figsize=(7, 6.9))
    heading(fig, 'Achille | CEBRA Behavior',
            'Position + Direction · stessi bin TRAIN delle griglie Soft', detail_y=.88)
    ax = fig.add_axes((.16, .22, .68, .58), projection='3d')
    draw_sphere(ax, data['embedding_unit'][indices], metadata)
    occupancy = percent(float(comparison['equal_area_occupancy_fraction']))
    radius = number(float(comparison['cap95_deg']), 0)
    fig.text(.5, .162, f'Celle {occupancy}  ·  Raggio 95% {radius}°', ha='center', color=INK, fontsize=11)
    add_position_scales(fig, (.17, .55), .09, .27)
    save(fig, 'CEBRA_RIFERIMENTO')


def learning_curves(runs, posthoc):
    fig, grid = plt.subplots(2, 3, figsize=(14.5, 8), sharex=True, sharey='col')
    heading(fig, 'Achille | Loss durante il training',
            'Position + Direction · CE nativa per blocchi di 100 update · stessa scala verticale entro ciascuna colonna')
    fig.subplots_adjust(left=.096, right=.975, bottom=.105, top=.764, wspace=.30, hspace=.25)
    handles = [Line2D([], [], color=TEMP_COLOR[t], lw=2.2, label=rf'$\tau_{{\rm emb}}$ = {number(t)}')
               for t in EMBED_TEMPS]
    handles.append(Line2D([], [], color=MUTED, ls=':', label=r'$H(Q)$ su un batch TRAIN fisso'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.05, .873), ncol=4, frameon=False, fontsize=11)
    chunks = np.arange(100, UPDATES + 1, 100)
    for col, target_tau in enumerate(TARGET_TEMPS):
        grid[0, col].set_title(rf'$\tau_{{\rm target}}$ = {number(target_tau)}', fontsize=13, color=INK, pad=10)
        entropy = {float(r['h_q']) for r in posthoc if float(r['metadata_temperature']) == target_tau}
        (h_q,) = entropy
        for row, arch in enumerate(ARCHITECTURES):
            ax = grid[row, col]
            for tau in EMBED_TEMPS:
                history = runs[arch, tau, target_tau][3]
                ax.plot(chunks, history.reshape(-1, 100).mean(axis=1), color=TEMP_COLOR[tau], lw=2)
            ax.axhline(h_q, color=MUTED, ls=':', lw=1.4)
            ax.set(xlim=(0, UPDATES), xticks=(0, 2500, 5000, 7500, UPDATES))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'.replace(',', '.')))
            decimals = 3 if target_tau == 1 else 2
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _, d=decimals: number(value, d)))
            curve_style(ax)
            if col == 0:
                ax.set_ylabel(f'{ARCH_LABEL[arch]}\nCE (nat)', fontsize=11)
    fig.supxlabel('Aggiornamento', y=.032, fontsize=11)
    save(fig, 'LOSS_TRAIN')


def temperature_axis(ax, values):
    ax.set_xscale('log')
    ax.set_xlim(values[0] / 1.12, values[-1] * 1.12)
    ax.xaxis.set_major_locator(FixedLocator(values))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'$\tau_{\rm emb}$ in valutazione', fontsize=11)
    curve_style(ax)


def frozen_behavior(posthoc):
    fig, grid = plt.subplots(2, 2, figsize=(12.8, 8.3))
    heading(fig, 'Position + Direction | Temperature a embedding fissi',
            'CNN di Achille · checkpoint finali · stesso batch TRAIN, 511 candidati per ancora')
    fig.subplots_adjust(left=.10, right=.963, bottom=.105, top=.759, wspace=.31, hspace=.38)
    for col, (fit_tau, target_tau) in enumerate(((1., .5), (.5, .1))):
        subset = sorted([r for r in posthoc if r['architecture'] == 'cnn'
                         and float(r['fit_embedding_temperature']) == fit_tau
                         and float(r['metadata_temperature']) == target_tau],
                        key=lambda r: float(r['eval_embedding_temperature']))
        temps = np.array([float(r['eval_embedding_temperature']) for r in subset])
        p_top, p_at_q_top, q_top, kl = ([float(r[key]) for r in subset]
                                      for key in ('p_top1', 'p_at_q_top', 'q_top', 'kl'))
        ax, loss = grid[:, col]
        ax.set_title(rf'Fit $\tau_{{\rm emb}}$ = {number(fit_tau)}, $\tau_{{\rm target}}$ = {number(target_tau)}',
                     fontsize=13, fontweight='semibold', color=INK, pad=10)
        ax.plot(temps, p_top, color=BLUE, marker='o', lw=2)
        ax.plot(temps, p_at_q_top, color=ORANGE, marker='s', mfc='white', ls='--', lw=1.7)
        ax.plot(temps, q_top, color=GREEN, ls=':', lw=2)
        ax.set_ylim(0, .023)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: percent(value)))
        loss.plot(temps, kl, color=INK, marker='o', lw=2)
        loss.set(yscale='log', ylim=(.001, 10), yticks=(.001, .01, .1, 1, 10))
        loss.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value)))
        temperature_axis(ax, temps)
        ax.set_xlabel('')
        temperature_axis(loss, temps)
    grid[0, 0].set_ylabel('Massa media per candidato')
    grid[1, 0].set_ylabel(r'$\mathrm{KL}(Q\,\Vert\,P)$ (nat, scala log)')
    handles = [Line2D([], [], color=BLUE, marker='o', label='P sul candidato preferito dal modello'),
               Line2D([], [], color=ORANGE, marker='s', mfc='white', ls='--', label='P sul candidato preferito dal target'),
               Line2D([], [], color=GREEN, ls=':', label='Picco di Q')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.05, .865), ncol=3, frameon=False, fontsize=10)
    save(fig, 'PROBABILITA_E_KL_BEHAVIOR')


def frozen_time():
    saved = [r for r in rows(TIME_PROBE) if r['method'] in ('Soft CNN Time', 'Soft Transformer Time')
             and r['seed'] == str(SEED)]
    temperatures = sorted({float(r['eval_embedding_temperature']) for r in saved})
    metrics = ('p_top1', 'p_at_q_top', 'q_top', 'kl')
    averaged = {}
    for arch, step, tau in product(ARCHITECTURES, (0, UPDATES), temperatures):
        probes = [r for r in saved if r['method'] == f'Soft {ARCH_LABEL[arch]} Time' and int(r['step']) == step
                  and float(r['eval_embedding_temperature']) == tau]
        if {(int(r['fold']), int(r['probe'])) for r in probes} != set(product(range(3), range(3))):
            raise ValueError('Incomplete frozen Soft-Time probes')
        averaged[arch, step, tau] = {k: mean(float(r[k]) for r in probes) for k in metrics}

    fig, (theory, probability, kl) = plt.subplots(1, 3, figsize=(15.2, 5.5))
    heading(fig, 'Soft-Time | Dalla probabilità teorica ai valori osservati',
            'Achille · seed 42 · media di 9 batch TRAIN fissi · varia solo la temperatura di valutazione', detail_y=.87)
    fig.subplots_adjust(left=.065, right=.981, top=.765, bottom=.28, wspace=.40)
    samples = np.geomspace(temperatures[0], temperatures[-1], 200)
    for count, color, label in ((511, MUTED, '511 candidati'), (4500, BLUE, '4.500 candidati')):
        theory.plot(samples, 1 / (1 + (count - 1) * np.exp(-2 / samples)), color=color, lw=2.1, label=label)
    theory.set_title('Limite con similarità coseno', fontsize=12, color=INK)
    theory.set_ylabel('Probabilità massima teorica')
    theory.legend(loc='lower left', bbox_to_anchor=(0, -.49), ncol=2, fontsize=9, frameon=False)
    for ax in (theory, probability):
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{number(100*value)}%'))
    probability.set_title('Massa sul positivo a +10 · fit finale', fontsize=12, color=INK)
    probability.set_ylabel('Probabilità media')
    probability.axhline(averaged['cnn', UPDATES, temperatures[0]]['q_top'], color=GREEN, ls=':', lw=2,
                        label='Q sul +10 (20,06%)')
    kl.set_title(r'$\mathrm{KL}(Q\,\Vert\,P)$ prima e dopo il fit', fontsize=12, color=INK)
    kl.set_ylabel('KL (nat)')
    kl.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 1)))
    for arch in ARCHITECTURES:
        label = ARCH_LABEL[arch]
        color = ARCH_COLOR[arch]
        probability.plot(temperatures, [averaged[arch, UPDATES, t]['p_at_q_top'] for t in temperatures],
                         color=color, marker='o' if arch == 'cnn' else 's', mfc='white', lw=1.8, label=f'P {label}')
        for step in (0, UPDATES):
            kl.plot(temperatures, [averaged[arch, step, t]['kl'] for t in temperatures], color=color,
                    ls='--' if step == 0 else '-', marker='o' if arch == 'cnn' else 's', mfc='white', lw=1.8)
    probability.legend(loc='lower left', bbox_to_anchor=(0, -.49), ncol=2, fontsize=9, frameon=False)
    handles = [Line2D([], [], color=ARCH_COLOR[a], marker=m, mfc='white', label=ARCH_LABEL[a])
               for a, m in (('cnn', 'o'), ('transformer', 's'))]
    handles += [Line2D([], [], color=MUTED, ls=ls, label=label)
                for ls, label in (('--', 'Inizio'), ('-', '10.000 update'))]
    kl.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, -.49), ncol=2, fontsize=9, frameon=False)
    for ax in (theory, probability, kl):
        temperature_axis(ax, temperatures)
    save(fig, 'SOFT_TIME_TEORIA_E_PRATICA')


def main():
    runs, metadata = source_runs()
    posthoc = [r for r in rows(RESULTS / 'EMBEDDING_TEMPERATURE_POSTHOC_TRAIN.csv')
               if r['target'] == TARGET and r['shuffle'] == 'False' and int(r['seed']) == SEED
               and int(r['step']) == UPDATES and int(r['fold']) == 0]
    if len(posthoc) != 18 * 6 or {int(r['k']) for r in posthoc} != {511}:
        raise ValueError('Unexpected P+D frozen-logit probes')
    OUT.mkdir(parents=True, exist_ok=True)
    for arch in ARCHITECTURES:
        embedding_grid(runs, metadata, arch)
    cebra_reference(metadata)
    learning_curves(runs, posthoc)
    frozen_behavior(posthoc)
    frozen_time()


if __name__ == '__main__':
    main()
