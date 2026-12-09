"""Additional figures from frozen macaque results; no model training."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from cebra_replica.monkey.figure3_style import DIRECTION_COLORS
from user_soft.monkey_data import load_train_validation
from user_soft.macaque_final_timecourse import ROOT, OUT


def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def traces(ax,xy,color):
    ax.plot(xy[:,0],xy[:,1],color=color,lw=1.2)
    ax.scatter(*xy[0],s=22,marker='o',color=color,zorder=3)
    ax.scatter(*xy[-1],s=30,marker='s',color=color,zorder=3)
    i=len(xy)//2
    ax.annotate('',xy=xy[i+5],xytext=xy[i-5],arrowprops=dict(arrowstyle='->',color=color,lw=1.2))


def legend(fig, onset=False):
    handles=[Line2D([0],[0],color=DIRECTION_COLORS[i],lw=2,label=f'{45*i}°') for i in range(8)]
    handles += [Line2D([0],[0],marker='o',color='black',linestyle='',label='Start'),
                Line2D([0],[0],marker='s',color='black',linestyle='',label='End')]
    if onset:
        handles.append(Line2D([0],[0],marker='^',color='black',linestyle='',label='Movement onset'))
    fig.legend(handles=handles,ncols=len(handles),loc='outside lower center',frameon=False,fontsize=8)


def dataset():
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    examples={}
    for ax,pop in zip(axes,('active','passive')):
        rows=load_train_validation(ROOT,pop)['train']
        for direction in range(8):
            selected=np.unique(rows.trial_id[rows.direction==direction])
            if not len(selected): continue
            data=[]
            for trial in selected:
                mask=rows.trial_id==trial
                data.append(rows.position_xy[mask])
            mean=np.stack(data).mean(0)
            traces(ax,mean,DIRECTION_COLORS[direction])
        ax.set(title=pop.capitalize(),aspect='equal',xlabel='X (cm)',ylabel='Y (cm)')
        ax.spines[['top','right']].set_visible(False)
        examples[pop]=dict(split='train',trials=int(len(np.unique(rows.trial_id))))
        if pop=='active': active=rows
    first=int(np.min(active.trial_id));idx=active.trial_id==first
    signals=active.neural[idx]
    channels=np.argsort(signals.std(axis=0))[-3:]
    for offset,ch in enumerate(channels):
        signal=signals[:,ch]
        standardized=(signal-signal.mean())/signal.std()
        axes[2].plot(active.time_id[idx]-100,standardized+5*offset,lw=1,label=f'Unit {ch+1}')
    axes[2].axvline(0,color='gray',linestyle='--',lw=1)
    axes[2].set(title='Neural activity: one trial',xlabel='Time from onset (ms)',ylabel='Z-score (offset for display)')
    axes[2].legend(frameon=False,fontsize=7)
    axes[2].spines[['top','right']].set_visible(False)
    examples['neural_example']=dict(trial_id=first,channels_zero_based=channels.tolist(),
        selection='three largest within-trial standard deviations for illustration',display='per-channel z-score')
    legend(fig);save(fig,'DATASET_ACTIVE_PASSIVE')
    return examples


def behavior_traces():
    src=ROOT/'results/figura_3/verifica_e_tracce'
    df=pd.read_csv(src/'FIGURE_3I_POINTS.csv')
    manifest=json.loads((src/'FIGURE_3I_MANIFEST.json').read_text(encoding='utf-8-sig'))
    fig,axes=plt.subplots(1,4,figsize=(14,4),layout='constrained',sharex=True,sharey=True)
    for selected in manifest['displayed_trials']:
        direction,trial=selected['direction'],selected['trial_id']
        block=df[df.trial_id.eq(trial)]
        truth=block[block.model.eq('CEBRA')].sort_values('time_ms')
        for ax,method in zip(axes,('Observed','CEBRA','Soft CNN','Soft Transformer')):
            g=truth if method=='Observed' else block[block.model.eq(method)].sort_values('time_ms')
            np.testing.assert_array_equal(g.time_ms,truth.time_ms)
            cols=['x_cm','y_cm'] if method=='Observed' else ['predicted_x_cm','predicted_y_cm']
            traces(ax,g[cols].to_numpy(),DIRECTION_COLORS[direction])
            onset=np.flatnonzero(g.time_ms.to_numpy()==100)
            if len(onset)==1:
                ax.scatter(*g[cols].to_numpy()[onset[0]],s=20,marker='^',color=DIRECTION_COLORS[direction])
    for ax,name in zip(axes,('Observed','CEBRA Position','Soft CNN Position','Soft Transformer Position')):
        ax.set(title=name,aspect='equal',xlabel='X (cm)')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Y (cm)')
    legend(fig,onset=True);save(fig,'TRAJECTORIES_BEHAVIOR_POSITION')


def loss_trajectory():
    d=pd.read_csv(OUT/'EXACT_DIAGNOSTICS.csv')
    d=d[(d.seed==42)&(d.case.isin(['full','sampled']))]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for case,color,ls in (('full','#376a9b','-'),('sampled','#c86127','--')):
        for split in ('train','valid'):
            g=d[(d.case==case)&(d.split==split)&(d.lag_ms==100)].sort_values('step')
            for ax,metric in zip(axes,('cross_entropy','kl_q_p')):
                ax.plot(g.step,g[metric],marker='o',ms=3,color=color,ls='-' if split=='train' else '--',
                        alpha=1 if case=='full' else .6,label=f'{case} {split}')
    for ax,title in zip(axes,('Cross-entropy','KL(Q || P)')):
        ax.set(title=title,xlabel='Update',ylabel='Exact diagnostic')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8);save(fig,'TIME_EXACT_TRAIN_VALID')


def main():
    examples=dataset();behavior_traces();loss_trajectory()
    (OUT/'ADDITIONAL_FIGURES_PROVENANCE.json').write_text(json.dumps(dict(dataset=examples,
        traces='3I frozen position held-out predictions on identical selected trial IDs; physical coordinates, no rotations',
        loss='fixed TRAIN/VALID Time Soft diagnostic at available seed42 checkpoints; no new fit'),indent=2),encoding='utf-8')
    print('Additional figures complete',flush=True)


if __name__=='__main__':
    main()
