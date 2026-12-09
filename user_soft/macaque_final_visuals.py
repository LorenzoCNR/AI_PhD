"""Create thesis plots and synchronized hand animation from frozen outputs."""
from pathlib import Path
import argparse
import json
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.lines import Line2D
from scipy.linalg import orthogonal_procrustes

from cebra_replica.monkey.figure3_style import DIRECTION_COLORS
from user_soft.data import sha256

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/figura_3/campagna_finale'
SRC = ROOT / 'results/figura_3/verifica_e_tracce'


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'{stem}.{extension}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def physical_traces():
    df = pd.read_csv(SRC/'FIGURE_3I_TIME_100MS_POINTS.csv')
    manifest = json.loads((SRC/'FIGURE_3I_TIME_100MS_MANIFEST.json').read_text(encoding='utf-8'))
    selected = manifest['displayed_trials']
    labels = ('CEBRA', 'Soft Full', 'Soft Reduced')
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), layout='constrained', sharex=True, sharey=True)
    extremes = []
    for direction, trial in selected:
        rows = df[df.trial_id.eq(trial)]
        truth = rows[rows.model.eq('CEBRA')].sort_values('time_ms')
        coords = truth[['x_cm','y_cm']].to_numpy()
        extremes.append(coords)
        for i, method in enumerate(('Observed', *labels)):
            block = truth if method == 'Observed' else rows[rows.model.eq(method)].sort_values('time_ms')
            np.testing.assert_array_equal(block.time_ms.to_numpy(), truth.time_ms.to_numpy())
            np.testing.assert_allclose(block[['x_cm','y_cm']], truth[['x_cm','y_cm']], atol=1e-5)
            columns = ['x_cm','y_cm'] if method == 'Observed' else ['predicted_x_cm','predicted_y_cm']
            xy = block[columns].to_numpy(dtype=float)
            extremes.append(xy)
            ax = axes[i]
            ax.plot(xy[:,0],xy[:,1],color=DIRECTION_COLORS[direction],lw=1)
            ax.scatter(*xy[0],s=12,color=DIRECTION_COLORS[direction],marker='o',zorder=3)
            ax.scatter(*xy[-1],s=20,color=DIRECTION_COLORS[direction],marker='s',zorder=3)
            mid=len(xy)//2
            ax.annotate('',xy=xy[mid+5],xytext=xy[mid-5],
                arrowprops=dict(arrowstyle='->',color=DIRECTION_COLORS[direction],lw=1))
            onset=np.flatnonzero(block.time_ms.to_numpy()==100)
            if len(onset)==1:
                ax.scatter(*xy[onset[0]],s=15,color=DIRECTION_COLORS[direction],marker='^',zorder=3)
    merged = np.concatenate(extremes)
    radius = np.max(np.abs(merged))*1.05
    for axis, title in zip(axes, ('Observed','CEBRA Time','Soft Transformer','Soft Transformer Reduced')):
        axis.set(title=title,xlim=(-radius,radius),ylim=(-radius,radius),aspect='equal',xlabel='X (cm)')
        axis.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Y (cm)')
    handles=[Line2D([0],[0],color=DIRECTION_COLORS[i],lw=2,label=f'{45*i}°') for i in range(8)]
    handles.extend([Line2D([0],[0],marker='o',color='black',linestyle='',label='Start'),
                    Line2D([0],[0],marker='s',color='black',linestyle='',label='End'),
                    Line2D([0],[0],marker='^',color='black',linestyle='',label='Movement onset')])
    fig.legend(handles=handles,ncols=11,loc='outside lower center',frameon=False,fontsize=8)
    save(fig,'TRAJECTORIES_TIME_100MS')
    return df, manifest


def aligned_manifolds():
    soft_prov=json.loads((ROOT/'results/figura_3/b/provenienza/Figure_3b_Soft_PROVENANCE.json').read_text(encoding='utf-8-sig'))
    cebra_prov=json.loads((ROOT/'results/figura_3/b/plot/Figure_3b_CEBRA_and_baselines_PROVENANCE.json').read_text(encoding='utf-8-sig'))
    paths=[
        ('CEBRA Direction',cebra_prov['methods']['CEBRA\nDirection']['embedding'],'embedding_raw',(2,0)),
        ('CEBRA Time',cebra_prov['methods']['CEBRA\nTime']['embedding'],'embedding_raw',(0,1))]
    for label, item in soft_prov['sources'].items():
        paths.append(('Soft '+label,item['embedding'],'embedding',tuple(item['axes_zero_based'])))
    base=ROOT/'results/monkey_figure3_paper_v1/stage02_embedding/figure3b_e_active_target_4d/seed_42/all_trials.npz'
    with np.load(base,allow_pickle=False) as data:
        reference={k:data[k].copy() for k in ('trial_id','time_id','direction','position_xy')}
    mapping=json.loads((ROOT/'results/monkey_figure3_v1/stage00_data/DATA_AND_SPLIT_PROVENANCE.json').read_text(encoding='utf-8-sig'))
    active_ids=np.asarray(mapping['session_trial_indices_by_split']['active']['all'])
    keys=reference['trial_id'].astype(np.int64)*600+reference['time_id']
    order=np.argsort(keys)
    keys=keys[order]
    reference={k:v[order] for k,v in reference.items()}
    def trajectories(values):
        pieces=[]
        for direction in range(8):
            mask=reference['direction']==direction
            t=reference['time_id'][mask]
            a=values[mask]
            pieces.append(np.stack([a[t==i].mean(0) for i in range(600)]))
        return np.stack(pieces)
    physical=trajectories(reference['position_xy'])
    target=physical[:,-1]-physical[:,0]
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    transforms=[]
    all_panels=[('Observed',physical)]
    for label, path, key, dims in paths:
        path=ROOT/Path(path.replace('\\','/'))
        with np.load(path,allow_pickle=False) as a:
            trial=a['trial_id'].astype(np.int64)
            if label in ('Soft CNN Direction','Soft Transformer Direction'):
                trial=active_ids[trial]
            ids=trial*600+a['time_id']
            idx=np.argsort(ids)
            np.testing.assert_array_equal(ids[idx],keys)
            np.testing.assert_array_equal(a['direction'][idx],reference['direction'])
            z=a[key][idx][:,dims].astype(float)
        traj=trajectories(z)
        translation=traj[:,0].mean(0)
        centered=traj-translation
        rotation,_=orthogonal_procrustes(centered[:,-1]-centered[:,0],target)
        np.testing.assert_allclose(rotation.T@rotation,np.eye(2),atol=1e-10)
        all_panels.append((label,centered@rotation))
        transforms.append(dict(method=label,source=path.relative_to(ROOT).as_posix(),sha256=sha256(path),
            axes=list(dims),translation=translation.tolist(),rotation=rotation.tolist(),
            calibration='direction mean displacement using all 193 active trials; visual descriptive only',
            determinant=float(np.linalg.det(rotation))))
    for ax,(title,traj) in zip(axes.flat,all_panels):
        for d in range(8):
            xy=traj[d]
            ax.plot(xy[:,0],xy[:,1],color=DIRECTION_COLORS[d],lw=1.5)
            ax.scatter(*xy[0],color=DIRECTION_COLORS[d],s=12,marker='o')
            ax.scatter(*xy[-1],color=DIRECTION_COLORS[d],s=20,marker='s')
            mid=len(xy)//2
            ax.annotate('',xy=xy[mid+5],xytext=xy[mid-5],
                arrowprops=dict(arrowstyle='->',color=DIRECTION_COLORS[d],lw=1))
        ax.scatter(0,0,color='black',marker='+',s=30,zorder=4)
        ax.set_title(title,fontsize=11)
        ax.set_aspect('equal',adjustable='datalim')
        ax.spines[['right','top']].set_visible(False)
    for ax in list(axes.flat)[len(all_panels):]:
        ax.set_visible(False)
    handles=[Line2D([0],[0],color=DIRECTION_COLORS[i],lw=2,label=f'{45*i}°') for i in range(8)]
    handles.extend([Line2D([0],[0],marker='o',color='black',linestyle='',label='Start'),
                    Line2D([0],[0],marker='s',color='black',linestyle='',label='End')])
    fig.legend(handles=handles,ncols=10,loc='outside lower center',frameon=False,fontsize=8)
    save(fig,'MANIFOLDS_DIRECTION_TIME_100MS')
    (OUT/'MANIFOLD_TRANSFORMS.json').write_text(json.dumps(transforms,indent=2),encoding='utf-8')


def animation(df, manifest):
    direction, trial=manifest['displayed_trials'][0]
    block=df[df.trial_id.eq(trial)]
    methods=('CEBRA','Soft Full','Soft Reduced')
    truth=block[block.model.eq('CEBRA')].sort_values('time_ms')
    values={'Observed':truth[['x_cm','y_cm']].to_numpy()}
    for method in methods:
        rows=block[block.model.eq(method)].sort_values('time_ms')
        np.testing.assert_array_equal(rows.time_ms,truth.time_ms)
        values[method]=rows[['predicted_x_cm','predicted_y_cm']].to_numpy()
    extent=max(np.abs(x).max() for x in values.values())*1.1
    fig,axes=plt.subplots(1,4,figsize=(12,3.8),layout='constrained',sharex=True,sharey=True)
    lines=[]; markers=[]
    for ax,(label,xy) in zip(axes,values.items()):
        ax.set(title=label,xlim=(-extent,extent),ylim=(-extent,extent),aspect='equal',xlabel='X (cm)')
        ax.spines[['top','right']].set_visible(False)
        line,=ax.plot([],[],color=DIRECTION_COLORS[direction],lw=2)
        point,=ax.plot([],[],marker='o',color=DIRECTION_COLORS[direction])
        lines.append(line);markers.append(point)
    axes[0].set_ylabel('Y (cm)')
    title=fig.suptitle('')
    steps=np.unique(np.r_[np.arange(0,len(truth),10),len(truth)-1])
    times=truth.time_ms.to_numpy()-100
    def update(index):
        for line, marker, xy in zip(lines,markers,values.values()):
            line.set_data(xy[:index+1,0],xy[:index+1,1])
            marker.set_data([xy[index,0]],[xy[index,1]])
        title.set_text(f'Hand position, direction {45*direction}°, time {times[index]:+d} ms')
        return (*lines,*markers,title)
    movie=FuncAnimation(fig,update,frames=steps,interval=80,blit=False)
    movie.save(OUT/'REACH_SYNCHRONIZED.gif',writer=PillowWriter(fps=12),dpi=90)
    sys.path.insert(0,str(OUT/'_dependencies'))
    try:
        import imageio_ffmpeg
        matplotlib.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
        movie.save(OUT/'REACH_SYNCHRONIZED.mp4',writer=FFMpegWriter(fps=12),dpi=120)
        mp4='REACH_SYNCHRONIZED.mp4'
    except (ImportError,AttributeError,RuntimeError,FileNotFoundError) as error:
        mp4=None
        print(f'MP4 unavailable: {error}',flush=True)
    plt.close(fig)
    (OUT/'ANIMATION_PROVENANCE.json').write_text(json.dumps(dict(
        trial_id=trial,direction=direction,seed=42,lag_ms=100,
        observed='measured hand coordinates, no video footage',
        methods=list(values),time='relative to movement onset, no new smoothing',frame_step_ms=10,
        transform='original physical coordinates',mp4=mp4),indent=2),encoding='utf-8')


def existing_tables():
    for filename in ('FIGURE_3H_COMMON_SUPPORT.pdf','FIGURE_3H_COMMON_SUPPORT.png',
                     'FIGURE_3H_MATCHED_SCORES.csv','FIGURE_3H_MATCHED_SUMMARY.csv',
                     'EXT8F_COMMON_SUPPORT.pdf','EXT8F_COMMON_SUPPORT.png',
                     'EXT8F_MATCHED_SCORES.csv','EXT8F_MATCHED_SUMMARY.csv'):
        shutil.copy2(SRC/filename,OUT/filename)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-animation',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    existing_tables()
    df,manifest=physical_traces()
    aligned_manifolds()
    if not args.no_animation:
        animation(df,manifest)
    print('Visuals complete',flush=True)


if __name__ == '__main__':
    main()
