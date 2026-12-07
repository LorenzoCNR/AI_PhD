"""Render requested full-recording rat reference and Achilles Soft panels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np

import rat_render_figura1_saved as original
import rat_insert_fig1d_ed3_tsne_20261029 as ref

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/figura_1/fig1d_ext3'
RATS = ('achilles', 'buddy', 'cicero', 'gatsby')


def save(fig, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('.png', '.pdf'):
        temp = target.with_name(target.name + '.partial' + ext)
        fig.savefig(temp, dpi=220, bbox_inches='tight', facecolor='white')
        temp.replace(target.with_suffix(ext))
    plt.close(fig)


def hide_3d_grid(ax):
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)


def plot(panels, rat, target, *, is_3d, paper, heading=None):
    if heading is None:
        heading = 'Figure 1D' if is_3d else 'Extended Data Figure 3'
    wide_gutters = paper and heading == 'Extended Data Figure 3'
    fig = plt.figure(figsize=(18 if wide_gutters else 17, 10), facecolor='white')
    grid = fig.add_gridspec(2, 6, left=.045, right=.875, top=.87, bottom=.10,
                            wspace=.52 if wide_gutters else .22, hspace=.34)
    positions = [(0, 1), (0, 3), (1, 0), (1, 2), (1, 4)] if paper else [
        (0, 1), (0, 3), (1, 1), (1, 3)]
    norm = Normalize(0, 1.6)
    for panel, (row, col) in zip(panels, positions, strict=True):
        three = bool(is_3d and panel['dimension'] == 3)
        ax = fig.add_subplot(grid[row, col:col+2], projection='3d' if three else None)
        z, behavior, valid = panel['z'], panel['behavior'], panel['mask']
        for column, cmap in ((2, 'cool'), (1, 'viridis')):
            mask = valid & (behavior[:, column] == 1)
            kw = dict(c=behavior[mask, 0], cmap=cmap, norm=norm, s=.7, linewidths=0, rasterized=True)
            if three:
                kw['depthshade'] = False
            ax.scatter(*(z[mask, j] for j in range(3 if three else 2)), **kw)
        ax.set_xlabel('Latent 1', labelpad=2)
        ax.set_ylabel('Latent 2', labelpad=2)
        if three:
            ax.set_zlabel('Latent 3', labelpad=2)
            ax.view_init(elev=22, azim=38)
            ax.set_box_aspect((1, 1, 1))
            hide_3d_grid(ax)
        for axis in (ax.xaxis, ax.yaxis, *([ax.zaxis] if three else [])):
            axis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=7, pad=0)
        ax.set_title(panel['title'], fontsize=9)
    for x, label, cmap in ((.895, 'Left', 'cool'), (.952, 'Right', 'viridis')):
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                           cax=fig.add_axes([x, .22, .014, .53]), ticks=[0, .5, 1, 1.5])
        bar.ax.yaxis.set_ticks_position('left' if label == 'Left' else 'right')
        bar.ax.tick_params(labelsize=7, pad=2)
        fig.text(x + .007, .19, label, ha='center', va='top', fontsize=8)
    fig.suptitle(f'{rat.capitalize()} — {heading}' + ('' if paper else ' — Soft'), fontsize=13)
    save(fig, target)


def paper(rat):
    source = ROOT / 'data/rat_hippocampus' / f'{rat}.jl'
    raw = np.asarray(joblib.load(source)['position'], dtype=np.float32)
    campaign = json.loads((original.source.SOFT / 'CAMPAIGN_STATE.json').read_text(encoding='utf-8'))
    panels, records = ref.load_paper_panels(rat, raw, source, campaign)
    indices = (0, 3, 2, 4, 5)
    selected = [panels[i] for i in indices]
    kept = [records[i] for i in indices]
    missing = [r for r in kept if r['status'] != 'verified']
    if missing:
        raise RuntimeError(f'Unavailable panels for {rat}: {missing}')
    name = (f'FIGURE_1D_{rat.upper()}_PAPER_METHODS_PIVAE_QZX' if rat == 'achilles'
            else f'FIGURE_1D_{rat.upper()}_PAPER_METHODS')
    fig1 = BASE / 'figure_1d/plot' / rat.capitalize() / name
    letter = dict(zip(RATS, 'abcd'))[rat]
    ed3 = BASE / 'figure_ext3/plot' / letter / rat.capitalize() / f'ED3_{rat.upper()}_PAPER_METHODS_PIVAE_QZX'
    plot(selected, rat, fig1, is_3d=True, paper=True)
    plot(selected, rat, ed3, is_3d=True, paper=True, heading='Extended Data Figure 3')
    provenance = BASE / 'figure_1d/provenienza' / rat.capitalize() / 'paper_five_methods.json'
    provenance.parent.mkdir(parents=True, exist_ok=True)
    provenance.write_text(json.dumps(dict(rat=rat, fit_scope='full recording', panels=kept,
        outputs={str(p.relative_to(ROOT)): original.sha256(p) for stem in (fig1,ed3)
                 for p in (stem.with_suffix('.png'),stem.with_suffix('.pdf'))}), indent=2) + '\n', encoding='utf-8')
    print(f'{rat}: Figure 1D and ED3 ready', flush=True)


def achilles_soft(arm):
    rat = 'achilles'
    source = ROOT / 'data/rat_hippocampus/achilles.jl'
    raw = np.asarray(joblib.load(source)['position'], dtype=np.float32)
    campaign = json.loads((original.source.SOFT / 'CAMPAIGN_STATE.json').read_text(encoding='utf-8'))
    specs = [s for s in original.source.SOFT_SPECS if s[2][0] == 'direction_position']
    behaviors, behavior_records = original.load_panels(rat, raw, original.sha256(source), specs, campaign)
    if any(r['status'] != 'verified' for r in behavior_records):
        raise RuntimeError(f'Unavailable behavior embeddings: {behavior_records}')
    temporal, temporal_records = [], []
    for arch, label in (('cnn','CNN'), ('transformer','Transformer')):
        if arm == 'full':
            folder = ROOT / 'results/time_soft/achilles' / f'full_{arch}_seed_42'
            manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            path = folder/'full_embedding.npz'
            if manifest['updates'] != 10000 or manifest['config']['mode'] != 'time_soft':
                raise RuntimeError(f'Incompatible fit: {folder}')
            digest = manifest['artifacts'][path.name]
        else:
            folder = BASE / 'stime_soft_time_ridotto_full_recording/fits/achilles/time_soft' / arch / 'seed_42'
            manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            path = folder/'embedding_full.npz'
            if manifest['steps'] != 10000 or manifest['config']['mode'] != 'time_soft':
                raise RuntimeError(f'Incompatible fit: {folder}')
            digest = manifest['artifacts'][path.name]
        if original.sha256(path) != digest:
            raise RuntimeError(f'Embedding checksum mismatch: {path}')
        with np.load(path, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['source_id'], np.arange(len(raw)))
            z = arrays['embedding_unit'].copy()
        if z.shape != (len(raw),3) or not np.isfinite(z).all():
            raise ValueError(f'Invalid embedding: {path}')
        temporal.append(dict(title=f'Soft {label}\nTime', z=z, behavior=raw,
                             mask=behaviors[0]['mask'], dimension=3))
        temporal_records.append(dict(title=f'Soft {label} Time', embedding=str(path.relative_to(ROOT)),
                                     embedding_sha256=digest, config=manifest['config']))
    panels = temporal + behaviors
    if arm == 'full':
        fig1 = BASE / 'figure_1d/plot/Achilles/FIGURE_1D_ACHILLES_SOFT_FULL_RECORDING'
        ed3 = BASE / 'figure_ext3/plot/a/Achilles/ED3_ACHILLES_SOFT_FULL_RECORDING'
    else:
        fig1 = BASE / 'figure_1d/plot/Achilles/FIGURE_1D_SOFT_REDUCED_SAMPLING'
        ed3 = BASE / 'figure_ext3/sampling_ridotto/a/Achilles/ED3_SOFT_REDUCED_SAMPLING'
    plot(panels, rat, fig1, is_3d=True, paper=False)
    plot(panels, rat, ed3, is_3d=False, paper=False)
    path = BASE / 'figure_1d/provenienza/Achilles' / f'soft_{arm}_four_panels.json'
    path.write_text(json.dumps(dict(rat=rat, sampling=arm, panels=temporal_records+behavior_records,
        note=('Position + Direction uses the full-sampling fit' if arm=='reduced' else 'all full sampling'),
        outputs={str(p.relative_to(ROOT)): original.sha256(p) for stem in (fig1,ed3)
                 for p in (stem.with_suffix('.png'),stem.with_suffix('.pdf'))}), indent=2) + '\n',encoding='utf-8')
    print(f'Achilles Soft {arm}: Figure 1D and ED3 ready', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper', nargs='*', choices=RATS, default=[])
    parser.add_argument('--achilles-soft', action='store_true')
    args = parser.parse_args()
    if args.achilles_soft:
        for arm in ('full','reduced'):
            achilles_soft(arm)
    for rat in args.paper:
        paper(rat)
