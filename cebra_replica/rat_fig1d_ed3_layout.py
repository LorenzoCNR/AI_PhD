"""Render the requested clean 1D/ED3 figure folders from existing embeddings."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np

import rat_fig1d_ed3_five_reference_and_achilles_soft as existing
import rat_render_figura1_saved as source
import rat_insert_fig1d_ed3_tsne_20261029 as reference

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/figura_1/fig1d_ext3'
RATS = ('achilles', 'buddy', 'cicero', 'gatsby')


def save_figure(fig, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        temporary = target.with_name(target.name + '.partial' + suffix)
        fig.savefig(temporary, dpi=220, facecolor='white')
        temporary.replace(target.with_suffix(suffix))
    plt.close(fig)


def draw_soft(panels, rat, target, is_3d, *, heading=None):
    if heading is None:
        heading = 'Figure 1D' if is_3d else 'Extended Data Figure 3'
    wide_gutters = heading == 'Extended Data Figure 3'
    columns = 2
    rows = math.ceil(len(panels) / columns)
    fig = plt.figure(figsize=(15 if wide_gutters else 14, 7 if rows == 1 else 11), facecolor='white')
    if is_3d and rows == 2:
        grid = fig.add_gridspec(rows, columns, left=.13, right=.82, top=.89, bottom=.11,
                                wspace=.30 if wide_gutters else .20, hspace=.24 if wide_gutters else .17)
    else:
        grid = fig.add_gridspec(rows, columns, left=.16, right=.78, top=.80 if rows == 1 else .87, bottom=.18,
                                wspace=.40 if wide_gutters else .25, hspace=.38)
    norm = Normalize(0, 1.6)
    for i, panel in enumerate(panels):
        ax = fig.add_subplot(grid[i // columns, i % columns], projection='3d' if is_3d else None)
        z, behavior, mask = panel['z'], panel['behavior'], panel['mask']
        for col, cmap in ((2,'cool'), (1,'viridis')):
            selected = mask & (behavior[:, col] == 1)
            kwargs = dict(c=behavior[selected,0], cmap=cmap, norm=norm, s=.7,
                          linewidths=0, rasterized=True)
            if is_3d:
                kwargs['depthshade'] = False
            ax.scatter(*(z[selected,j] for j in range(3 if is_3d else 2)), **kwargs)
        ax.set_title(panel['title'], fontsize=10)
        ax.set_xlabel('Latent 1', labelpad=2)
        ax.set_ylabel('Latent 2', labelpad=2)
        if is_3d:
            ax.set_zlabel('Latent 3', labelpad=-4)
            ax.view_init(elev=22, azim=38)
            ax.set_box_aspect((1,1,1))
            existing.hide_3d_grid(ax)
        for axis in (ax.xaxis, ax.yaxis, *([ax.zaxis] if is_3d else [])):
            axis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8, pad=0)
    for x, label, cmap in ((.865,'Left','cool'),(.945,'Right','viridis')):
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                           cax=fig.add_axes([x,.25,.015,.50]),ticks=[0,.5,1,1.5])
        bar.ax.yaxis.set_ticks_position('left' if label == 'Left' else 'right')
        bar.ax.tick_params(labelsize=8, pad=2)
        fig.text(x+.007,.21,label,ha='center',fontsize=9)
    fig.suptitle(f'{rat.capitalize()} — {heading} — Soft', fontsize=13, y=.98)
    save_figure(fig,target)


def soft_panels(rat, arm, raw, campaign):
    specs = [s for s in source.source.SOFT_SPECS if s[2][0]=='direction_position']
    behavior, behavior_records = source.load_panels(rat, raw,
        source.sha256(ROOT/'data/rat_hippocampus'/f'{rat}.jl'), specs, campaign)
    if any(r['status']!='verified' for r in behavior_records):
        raise RuntimeError(f'Unavailable behavior fit: {rat} {behavior_records}')
    if arm=='full':
        panels, records = [], []
        encoders = [('cnn', 'CNN'), ('transformer', 'Transformer')]
        recordings = [ROOT / 'results/time_soft' / rat / f'full_{arch}_seed_42'
                      for arch, _ in encoders]
        if rat == 'achilles' or all((folder / 'manifest.json').exists() for folder in recordings):
            for (_, label), folder in zip(encoders, recordings, strict=True):
                manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
                path=folder/'full_embedding.npz'
                if (manifest['rat'] != rat or manifest['scope'] != 'full'
                        or manifest['updates'] != 10000 or manifest['config']['mode'] != 'time_soft'):
                    raise ValueError(f'Unexpected fit: {folder}')
                if source.sha256(path)!=manifest['artifacts'][path.name]:
                    raise ValueError(f'Embedding checksum mismatch: {path}')
                with np.load(path,allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['source_id'],np.arange(len(raw)))
                    z=data['embedding_unit'].copy()
                panels.append(dict(title=f'Soft {label}\nTime',z=z,behavior=raw,
                                   mask=behavior[0]['mask'],dimension=3))
                records.append(dict(title=f'Soft {label} Time',embedding=str(path.relative_to(ROOT)),
                                    embedding_sha256=source.sha256(path)))
        return panels+behavior, records+behavior_records
    panels, records = [], []
    for mode,title in (('time_soft','Time'),):
        for arch,label in (('cnn','CNN'),('transformer','Transformer')):
            folder=BASE/'stime_soft_time_ridotto_full_recording/fits'/rat/mode/arch/'seed_42'
            manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            path=folder/'embedding_full.npz'
            if manifest['status']!='complete' or manifest['steps']!=10000:
                raise ValueError(f'Incomplete fit: {folder}')
            if source.sha256(path)!=manifest['artifacts'][path.name]:
                raise ValueError(f'Embedding checksum mismatch: {path}')
            with np.load(path,allow_pickle=False) as data:
                np.testing.assert_array_equal(data['source_id'],np.arange(len(raw)))
                z=data['embedding_unit'].copy()
            panels.append(dict(title=f'Soft {label}\n{title}',z=z,behavior=raw,
                               mask=behavior[0]['mask'],dimension=3))
            records.append(dict(title=f'Soft {label} {title}',embedding=str(path.relative_to(ROOT)),
                                embedding_sha256=source.sha256(path)))
    for arch,label in (('cnn','CNN'),('transformer','Transformer')):
        folder=BASE/'stime_soft_position_direction_ridotto/fits'/rat/arch/'seed_42'
        manifest_path=folder/'manifest.json'
        if not manifest_path.exists():
            continue
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        path=folder/'embedding_full.npz'
        if manifest['status']!='complete' or manifest['steps']!=10000 or source.sha256(path)!=manifest['artifacts'][path.name]:
            raise ValueError(f'Invalid reduced behavior fit: {folder}')
        with np.load(path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data['source_id'],np.arange(len(raw)))
            z=data['embedding_unit'].copy()
        panels.append(dict(title=f'Soft {label}\nPosition + Direction',z=z,behavior=raw,
                           mask=behavior[0]['mask'],dimension=3))
        records.append(dict(title=f'Soft {label} Position + Direction',embedding=str(path.relative_to(ROOT)),
                            embedding_sha256=source.sha256(path)))
    return panels,records


def render_ext3_full_soft(rats):
    campaign = json.loads((source.source.SOFT / 'CAMPAIGN_STATE.json').read_text(encoding='utf-8'))
    delivery = ROOT / 'results/risultati_finali_definitivi/ratti/figura_X3/soft/full'
    audit = ROOT / 'audits/fig1d_ext3_layout_2026-11-26.json'
    provenance = json.loads(audit.read_text(encoding='utf-8')) if audit.exists() else {}
    for rat in rats:
        raw = np.asarray(joblib.load(ROOT / 'data/rat_hippocampus' / f'{rat}.jl')['position'], dtype=np.float32)
        panels, records = soft_panels(rat, 'full', raw, campaign)
        if len(panels) != 4:
            raise RuntimeError(f'Both full-recording Time fits are required for {rat}')
        delivered = delivery / ('Achille' if rat == 'achilles' else rat.capitalize())
        draw_soft(panels, rat, delivered, True, heading='Extended Data Figure 3')
        provenance.setdefault(rat, {})['soft_full_delivery'] = {
            'panels': records,
            'outputs': [str(delivered.with_suffix(ext).relative_to(ROOT)) for ext in ('.png', '.pdf')],
        }
        print(f'{rat}: Ext3 Soft complete figure replaced', flush=True)
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def main(rats=RATS):
    existing.save = save_figure
    campaign=json.loads((source.source.SOFT/'CAMPAIGN_STATE.json').read_text(encoding='utf-8'))
    audit=ROOT/'audits/fig1d_ext3_layout_2026-11-26.json'
    provenance=json.loads(audit.read_text(encoding='utf-8')) if audit.exists() else {}
    for rat in rats:
        file=ROOT/'data/rat_hippocampus'/f'{rat}.jl'
        raw=np.asarray(joblib.load(file)['position'],dtype=np.float32)
        panels,records=reference.load_paper_panels(rat,raw,file,campaign)
        indices=(0,3,2,4,5)
        selected=[panels[i] for i in indices]
        chosen=[records[i] for i in indices]
        if any(r['status']!='verified' for r in chosen):
            raise RuntimeError(f'Missing reference panels: {rat}: {chosen}')
        paper_outputs=[]
        if rat=='achilles':
            dest=BASE/'figure_1d/metodi_paper/ACHILLES'
            existing.plot(selected,rat,dest,is_3d=True,paper=True)
            paper_outputs.append(dest)
        dest=BASE/'figure_ext3/metodi_paper'/rat.capitalize()
        existing.plot(selected,rat,dest,is_3d=True,paper=True,heading='Extended Data Figure 3')
        paper_outputs.append(dest)
        provenance[rat]={'paper':chosen,'paper_outputs':[str(p.relative_to(ROOT)) for p in paper_outputs]}
        for arm in ('full','ridotto'):
            panels,records=soft_panels(rat,'full' if arm=='full' else 'reduced',raw,campaign)
            targets=[]
            if rat=='achilles':
                dest=BASE/'figure_1d/soft'/arm/'ACHILLES'
                draw_soft(panels,rat,dest,True)
                targets.append(dest)
            dest=BASE/'figure_ext3/soft'/arm/rat.capitalize()
            draw_soft(panels,rat,dest,True,heading='Extended Data Figure 3')
            targets.append(dest)
            provenance[rat][f'soft_{arm}']={'panels':records,'outputs':[str(p.relative_to(ROOT)) for p in targets]}
        print(f'{rat}: completed',flush=True)
    audit.parent.mkdir(parents=True,exist_ok=True)
    audit.write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rats', nargs='+', choices=RATS, default=list(RATS))
    parser.add_argument('--ext3-soft-full', action='store_true')
    args=parser.parse_args()
    if args.ext3_soft_full:
        render_ext3_full_soft(args.rats)
    else:
        main(args.rats)
