"""Render the two behavior-supervised Soft panels from verified frozen 3D fits."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

import rat_rebuild_1d_ed3_20261027 as source


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'figura_1_2026-11-01'
RATS = ('achilles', 'buddy', 'cicero', 'gatsby')
COLORS = {'Left': 'cool', 'Right': 'viridis'}
POSITION_SCALE = (0., 1.6)
POSITION_TICKS = (0., .5, 1., 1.5)


def sha256(path):
    return source.sha(path)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def load_panels(rat, campaign):
    data_path = ROOT / 'data' / 'rat_hippocampus' / f'{rat}.jl'
    raw = np.asarray(joblib.load(data_path)['position'], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all():
        raise ValueError(f'Invalid behavior matrix: {rat}')
    specs = tuple(spec for spec in source.SOFT_SPECS if spec[2][0] == 'direction_position')
    if len(specs) != 2 or [spec[2][1] for spec in specs] != ['cnn', 'transformer']:
        raise ValueError('Expected precisely CNN and Transformer behavior-only configurations')
    panels = [source.read_panel(rat, raw, sha256(data_path), spec, campaign) for spec in specs]
    for panel in panels:
        panel['dimension'] = 3
    for key in ('behavior', 'mask'):
        if not np.array_equal(panels[0][key], panels[1][key]):
            raise ValueError(f'CNN/Transformer {key} support differs: {rat}')
    ids = []
    for panel in panels:
        with np.load(ROOT / panel['record']['embedding'], allow_pickle=False) as data:
            ids.append({key: data[key].copy() for key in ('source_id', 'trial_id', 'time_id', 'valid_mask')})
    for key in ids[0]:
        if not np.array_equal(ids[0][key], ids[1][key]):
            raise ValueError(f'CNN/Transformer identity mapping differs: {rat}/{key}')
    return panels, data_path


def draw(panels, rat, target):
    fig = plt.figure(figsize=(13.5, 5.8), facecolor='white')
    grid = fig.add_gridspec(1, 2, left=.025, right=.83, top=.86, bottom=.17, wspace=.13)
    norm = Normalize(*POSITION_SCALE)
    for i, panel in enumerate(panels):
        ax = fig.add_subplot(grid[0, i], projection='3d')
        z, behavior, mask = panel['z'], panel['behavior'], panel['mask']
        for column, name in ((2, 'Left'), (1, 'Right')):
            selected = mask & (behavior[:, column] == 1)
            ax.scatter(z[selected, 0], z[selected, 1], z[selected, 2],
                       c=behavior[selected, 0], cmap=COLORS[name], norm=norm,
                       s=.7, linewidths=0, rasterized=True, depthshade=False)
        ax.view_init(elev=22, azim=38)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel('Latent 1', labelpad=2)
        ax.set_ylabel('Latent 2', labelpad=2)
        ax.set_zlabel('Latent 3', labelpad=2)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8, pad=0)
        name = 'Soft CNN' if i == 0 else 'Soft Transformer'
        ax.set_title(f'{name}\nPosition + Direction', fontsize=12, pad=10)
    for x, name in ((.865, 'Left'), (.94, 'Right')):
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=COLORS[name]),
                           cax=fig.add_axes([x, .26, .013, .43]), ticks=POSITION_TICKS)
        bar.ax.tick_params(labelsize=8, pad=3)
        fig.text(x + .0065, .23, name, ha='center', va='top', fontsize=10)
    fig.text(.91, .73, 'Position (m)', ha='center', fontsize=10)
    fig.suptitle(rat.capitalize(), fontsize=16, y=.98)
    fig.text(.43, .045, 'Full-recording fit | 3D | Seed 42', ha='center', fontsize=10)
    target.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.png', '.pdf'):
        fig.savefig(target.with_suffix(extension), dpi=220, facecolor='white')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    output.relative_to(ROOT / 'results')
    campaign_path = source.SOFT / 'CAMPAIGN_STATE.json'
    campaign = json.loads(campaign_path.read_text(encoding='utf-8'))
    prepared = {rat: load_panels(rat, campaign) for rat in RATS}
    if args.check_only:
        print(json.dumps({rat: [p['record'] for p in panels] for rat, (panels, _) in prepared.items()}, indent=2))
        return
    targets = {rat: output / 'plot' / 'd' / rat.capitalize() /
               f'FIGURE_1D_{rat.upper()}_SOFT_BEHAVIOR_ONLY' for rat in RATS}
    if not args.overwrite:
        for target in targets.values():
            for extension in ('.png', '.pdf'):
                if target.with_suffix(extension).exists():
                    raise FileExistsError(target.with_suffix(extension))
    records = {}
    for rat, (panels, data_path) in prepared.items():
        target = targets[rat]
        draw(panels, rat, target)
        outputs = {relative(target.with_suffix(ext)): sha256(target.with_suffix(ext)) for ext in ('.png', '.pdf')}
        records[rat] = dict(
            status='verified_sources_rendered', figure='1D', rat=rat,
            training_performed=False, new_inference_performed=False,
            fit_scope='full_recording', plotted_split='full_recording_valid_window_rows',
            held_out=False, source_data=relative(data_path), source_data_sha256=sha256(data_path),
            campaign_state=relative(campaign_path), campaign_state_sha256=sha256(campaign_path),
            target='behavior only: joint raw (position,right,left) Euclidean metadata; no time target',
            input_policy='legacy_concat; not the later trial-safe Figure 2C campaign',
            support='CNN and Transformer have identical saved IDs, behavior, trial/time mapping and valid mask. Paper panels retain their separately documented support.',
            renderer=relative(Path(__file__)), renderer_sha256=sha256(Path(__file__)),
            position_scale_m=list(POSITION_SCALE), position_ticks_m=list(POSITION_TICKS),
            direction_colors=COLORS, panels=[dict(status='verified', **p['record']) for p in panels],
            outputs=outputs)
        manifest_path = output / 'processo' / 'provenienza' / 'd' / rat.capitalize() / 'SOFT_BEHAVIOR_ONLY_PROVENANCE.json'
        write_json(manifest_path, records[rat])
    index = dict(created_utc=datetime.now(timezone.utc).isoformat(), figure='1D',
                 active_soft_condition='behavior_only', training_performed=False,
                 note='Use two-panel Soft behavior-only outputs; six-condition Soft and interactive views remain historical.',
                 rats={rat: dict(soft_png=relative(targets[rat].with_suffix('.png')),
                                 soft_pdf=relative(targets[rat].with_suffix('.pdf')),
                                 paper_png=relative(output / 'plot' / 'd' / rat.capitalize() / f'FIGURE_1D_{rat.upper()}_PAPER_METHODS.png'),
                                 provenance=relative(output / 'processo' / 'provenienza' / 'd' / rat.capitalize() / 'SOFT_BEHAVIOR_ONLY_PROVENANCE.json'),
                                 plotted_rows=records[rat]['panels'][0]['plotted_rows']) for rat in RATS})
    write_json(output / 'FIGURE_1D_CURRENT_INDEX.json', index)
    lines = ['# Figura 1D: selezione corrente', '',
             'Soft: solo Position + Direction, CNN e Transformer, fit full-recording nativi 3D seed 42. Nessun nuovo training o inference.',
             'Posizione e direzione guidano il training; gli stessi metadati colorano questa visualizzazione descrittiva. Non e una valutazione held-out.',
             'CNN e Transformer mostrano gli stessi ID e la stessa valid-mask per ogni ratto. I pannelli Paper conservano il proprio supporto, che puo essere diverso.', '',
             '| Ratto | Soft PNG | Soft PDF | Righe mostrate per modello |', '|---|---|---|---:|']
    for rat in RATS:
        base = f'plot/d/{rat.capitalize()}/{targets[rat].name}'
        lines.append(f'| {rat.capitalize()} | [PNG]({base}.png) | [PDF]({base}.pdf) | {index["rats"][rat]["plotted_rows"]} |')
    lines += ['', 'I file precedenti *_SOFT.png/.pdf a sei condizioni e gli HTML di Achilles rimangono versioni storiche. Per la selezione corrente usare i file *_SOFT_BEHAVIOR_ONLY.',
              'I pannelli Paper esistenti non sono stati rigenerati. UMAP non disponibile nel ramo full-recording per Buddy, Cicero e Gatsby; non sono stati sostituiti con fit di altri protocolli.',
              'Manifest completi: processo/provenienza/d/<Rat>/SOFT_BEHAVIOR_ONLY_PROVENANCE.json; indice macchina: FIGURE_1D_CURRENT_INDEX.json.']
    (output / 'FIGURE_1D_CURRENT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='complete', output=relative(output), rats={rat: index['rats'][rat]['plotted_rows'] for rat in RATS}, training_performed=False), indent=2))


if __name__ == '__main__':
    main()
