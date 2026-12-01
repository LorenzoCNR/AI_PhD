"""Complete the 10-seed reduced Soft campaign shared by Figure 1E and ED4."""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import psutil
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from filelock import FileLock

from cebra_replica import rat_rebuild_1e_ed4_metrics_10seed as metrics
from user_soft.data import assert_disjoint, load_official_splits, sha256
from user_soft.rat_runner import atomic_json, now

from . import run_achilles_reduced_sampling as sampling
from . import run_time_soft as temporal
from . import soft_trial_safe as encoder


ROOT = sampling.ROOT
OUT = ROOT/'results/stime_condivise_1e_ext4_2d/sampling_ridotto'
PRIOR = ROOT/'results/figura_1/fig1d_ext3/stime_soft_time_ridotto_full_recording/campaign_state.json'
PRIOR_FITS = PRIOR.parent/'fits'
ACHILLES = sampling.OUTPUT
RATS = ('achilles','buddy','cicero','gatsby')
SEEDS = tuple(range(42,52))
PREVIOUS = (42,44,47)
FOLDS = (0,1,2)
MODES = ('time_soft','time_behavior_soft')
ARCHES = ('cnn','transformer')
NAMES = {'time_soft':'Time', 'time_behavior_soft':'Time + Position + Direction'}
FIG1E_STEMS = ('FIGURE_1E_CONSISTENCY_BASELINES', 'FIGURE_1E_CONSISTENCY_SOFT')


def prepare(rat):
    folds = {}
    for fold in FOLDS:
        rows = load_official_splits(ROOT,rat,fold)
        assert_disjoint(rows)
        folds[fold] = {split:temporal.prepare_windows({key:getattr(data,key) for key in
                            ('neural','behavior',*temporal.ROW_FIELDS)}) for split,data in rows.items()}
        for split,data in rows.items():
            neural=torch.as_tensor(data.neural)
            centers=torch.arange(len(neural)).clamp(5,len(neural)-5)
            folds[fold][split]['legacy_windows']=neural[centers[:,None]+torch.arange(-5,5)]
    return folds


def fit_folder(rat, seed, mode, arch, fold):
    base = ACHILLES if rat=='achilles' and seed in PREVIOUS else OUT/'fits'/rat
    return base/'fits'/f'seed_{seed}'/mode/arch/'delta_10'/f'fold_{fold}'


def reuse(rat, seed, mode, arch, fold, data):
    folder = fit_folder(rat,seed,mode,arch,fold)
    path = folder/'result.json'
    if not path.is_file():
        return None
    result=json.loads(path.read_text(encoding='utf-8'))
    if (result['seed'], result['fold'], result['mode'], result['architecture'],result['delta'],result['steps']) != (
            seed,fold,mode,arch,10,10000):
        raise ValueError(f'Incompatible saved fit: {path}')
    checkpoint=encoder._read_checkpoint(folder/'checkpoint.pt')
    if checkpoint['step']!=10000 or checkpoint['config']['source_sha256']!=encoder._data_hash(data['train'],{}):
        raise ValueError(f'Incomplete or incompatible checkpoint: {folder}')
    for split in ('train','valid','test'):
        with np.load(folder/f'{split}_embedding.npz',allow_pickle=False) as a:
            np.testing.assert_array_equal(a['source_id'],data[split]['source_id'].numpy())
            np.testing.assert_array_equal(a['trial_id'],data[split]['trial_id'].numpy())
            if not np.isfinite(a['embedding_unit']).all():
                raise ValueError(f'Nonfinite embedding: {folder}/{split}')
    return result


def estimated_time():
    rows=[]
    for rat in RATS:
        for mode in MODES:
            for arch in ARCHES:
                p=PRIOR_FITS/rat/mode/arch/'seed_42/manifest.json'
                r=json.loads(p.read_text(encoding='utf-8'))
                rows.append(dict(rat=rat,mode=mode,architecture=arch,full_recording_seconds=r['training_seconds']))
    frame=pd.DataFrame(rows)
    ratios={}
    with (ACHILLES/'seed_comparison.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['seed']=='42' and row['delta']=='10':
                match=frame[(frame['rat']=='achilles') & (frame['mode']==row['mode']) &
                            (frame['architecture']==row['architecture'])]
                ratios[(row['mode'],row['architecture'])]=float(row['reduced_seconds'])/float(match['full_recording_seconds'].iloc[0])
    remaining=[]
    for row in rows:
        count=(7 if row['rat']=='achilles' else 10)*3
        seconds=row['full_recording_seconds']*ratios[row['mode'],row['architecture']]
        remaining.append(dict(**row, remaining_fits=count, estimated_split_seconds=seconds,
                              estimated_training_hours=count*seconds/3600))
    atomic_json(OUT/'time_estimate.json',dict(created=now(),method='rat full-recording active seconds scaled by Achilles split/full ratio',
        caveat='estimates active training only; diagnostic, loading, scoring and rendering extra',
        estimated_training_hours=sum(r['estimated_training_hours'] for r in remaining),rows=remaining))


def compute_statistics():
    run_rows, cross_rows, decoding, inventory, blockers = [],[],[],[],[]
    for mode in MODES:
        for arch in ARCHES:
            method=f'Soft {arch} {NAMES[mode]} sampling ridotto'
            for fold in FOLDS:
                data={rat:load_official_splits(ROOT,rat,fold) for rat in RATS}
                trains={}
                for rat in RATS:
                    for seed in SEEDS:
                        folder=fit_folder(rat,seed,mode,arch,fold)
                        result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
                        if result['steps'] != 10000:
                            raise ValueError(f'Incomplete fit: {folder}')
                        with np.load(folder/'train_embedding.npz',allow_pickle=False) as a:
                            np.testing.assert_array_equal(a['source_id'],data[rat]['train'].source_id)
                            trains[rat,seed]=(a['embedding_unit'].copy(),data[rat]['train'].behavior,a['source_id'].copy())
                        inventory.append(dict(method=method,rat=rat,seed=seed,fold=fold,
                            train_embedding=str((folder/'train_embedding.npz').relative_to(ROOT)),
                            train_embedding_sha256=sha256(folder/'train_embedding.npz')))
                        decoding.append(dict(method=method,rat=rat,seed=seed,fold=fold,**result['reduced']))
                for rat in RATS:
                    for seed in SEEDS:
                        a=trains[rat,seed]
                        for peer in SEEDS:
                            if seed==peer: continue
                            b=trains[rat,peer]
                            np.testing.assert_array_equal(a[2],b[2])
                            run_rows.append(dict(method=method,rat=rat,fold=fold,seed=seed,peer=peer,
                                                 value=metrics.r2(a[0],b[0])))
                for seed in SEEDS:
                    binned={}
                    for rat in RATS:
                        z,y,_=trains[rat,seed]
                        binned[rat],missing=metrics.bins(z,y,True)
                        if binned[rat] is None:
                            blockers.append(dict(method=method,rat=rat,fold=fold,seed=seed,missing_bins=missing))
                    for rat in RATS:
                        for peer in RATS:
                            if rat!=peer and binned[rat] is not None and binned[peer] is not None:
                                cross_rows.append(dict(method=method,rat=rat,fold=fold,seed=seed,peer=peer,
                                                       value=metrics.r2(binned[rat],binned[peer])))
    folder=OUT/'statistics'
    folder.mkdir(exist_ok=True)
    for name, rows in (('embedding_inventory',inventory),('heldout_decoding',decoding),
                       ('train_run_consistency',run_rows),('train_cross_subject_consistency',cross_rows),('blockers',blockers)):
        if rows: pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)
    run=pd.DataFrame(run_rows).assign(metric='train_run_r2')
    cross=pd.DataFrame(cross_rows).assign(metric='train_cross_subject_r2')
    points=pd.concat([run,cross],ignore_index=True).groupby(['method','rat','metric','seed','peer'],as_index=False).agg(
        value=('value','mean'),n_folds=('fold','nunique'))
    if not (points.n_folds==3).all():
        raise ValueError('Incomplete consistency comparisons across folds')
    points['value']*=100
    points.to_csv(folder/'ed4_plot_values_paper_aggregation.csv',index=False)
    summary=points.groupby(['method','rat','metric'])['value'].agg(n_points='count',median='median',mean='mean',
        sd='std',q25=lambda v:v.quantile(.25),q75=lambda v:v.quantile(.75)).reset_index()
    summary.to_csv(folder/'ed4_summary_paper_aggregation.csv',index=False)
    matrix=cross.groupby(['method','rat','peer'],as_index=False).agg(mean_r2=('value','mean'),n_scores=('value','size'))
    matrix['mean_r2_percent']=100*matrix['mean_r2']
    matrix.to_csv(folder/'figure1e_cross_subject_matrix_values.csv',index=False)
    atomic_json(folder/'manifest.json',dict(status='partial' if blockers else 'complete',blockers=len(blockers),
        split='train',aggregation='mean across 3 folds, peer comparisons kept separately',
        source='same binning and R2 code as previous 10-seed campaign',updated=now()))
    render_statistics(matrix,points)
    return blockers


def save_plot(fig, path, **kwargs):
    temporary = path.with_stem(f'.{path.stem}.rendering')
    try:
        fig.savefig(temporary, **kwargs)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def render_statistics(matrix, points, *, display_labels=None, figure1e_only=False):
    previous=ROOT/'results/stime_condivise_1e_ext4_2d/seed_extension_10seed/paper_statistics_10seed/run_001'
    old_matrix=pd.read_csv(previous/'figure1e_cross_subject_matrix_values.csv').rename(columns={'peer_rat':'peer'})
    old_points=pd.read_csv(previous/'ed4_plot_values_paper_aggregation.csv')
    # Replace superseded time-dependent Soft methods; the behavior-only standard baseline is retained.
    old_matrix=old_matrix[~old_matrix['method'].str.contains('Soft .*time_direction_position',regex=True)]
    old_points=old_points[~old_points['method'].str.contains('Soft .*time_direction_position',regex=True)]
    matrix=pd.concat([old_matrix[['method','rat','peer','mean_r2_percent']],
                      matrix[['method','rat','peer','mean_r2_percent']]],ignore_index=True)
    points=pd.concat([old_points[old_points['metric'].isin(('train_run_r2','train_cross_subject_r2'))]
                      [['method','rat','metric','seed','peer','value']],
                      points[['method','rat','metric','seed','peer','value']]],ignore_index=True)
    out1=ROOT/'results/figura_1/fig1e/output/plot/sampling_ridotto'
    out4=ROOT/'results/figura_1/ext4/output/plot/sampling_ridotto'
    out1.mkdir(parents=True,exist_ok=True)
    out4.mkdir(parents=True,exist_ok=True)
    methods=matrix['method'].drop_duplicates().tolist()
    display_labels=display_labels or {}
    methods=list(dict.fromkeys([m for m in display_labels if m in methods]+methods))
    baselines=[m for m in methods if not m.startswith('Soft ')]
    soft=[m for m in methods if m.startswith('Soft ')]
    figure1e_baselines=[m for m in baselines if m != 'conv-piVAE q(z|x,u)']
    for group,columns,stem in zip((figure1e_baselines,soft),(4,3),FIG1E_STEMS):
        rows=int(np.ceil(len(group)/columns))
        fig,axes=plt.subplots(rows,columns,figsize=(3.5*columns,3.45*rows),
                              squeeze=False,constrained_layout=True)
        for ax,method in zip(axes.flat,group):
            current=matrix[matrix['method']==method].pivot(index='rat',columns='peer',values='mean_r2_percent')
            current=current.reindex(index=RATS,columns=RATS)
            picture=ax.imshow(current.to_numpy(dtype=float),cmap='viridis',vmin=0,vmax=100)
            title=display_labels.get(method,method).replace(' – ','\n',1)
            ax.set_title(title,fontsize=10)
            ax.set_xticks(range(4),RATS,rotation=35,ha='right',fontsize=8)
            ax.set_yticks(range(4),RATS,fontsize=8)
            for i in range(4):
                for j in range(4):
                    value=current.iloc[i,j]
                    if pd.notna(value):
                        ax.text(j,i,f'{value:.1f}',ha='center',va='center',fontsize=9,
                                color='white' if value<55 else 'black')
        for ax in list(axes.flat)[len(group):]:
            ax.set_visible(False)
        fig.colorbar(picture,ax=list(axes.flat),label='R² (%)',shrink=.65)
        for ext in ('png','pdf'):
            save_plot(fig,out1/f'{stem}.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    if figure1e_only:
        return
    for rat in RATS:
        subset=points[points.rat==rat]
        labels=[m for m in baselines+soft if m in set(subset.method)]
        fig,axes=plt.subplots(1,2,figsize=(14.4,6.8),sharey=True)
        fig.subplots_adjust(left=.32,right=.98,top=.85,bottom=.17,wspace=.16)
        for ax,metric,title in zip(axes,('train_cross_subject_r2','train_run_r2'),('Consistency across subjects','Consistency across runs')):
            for i,label in enumerate(labels):
                vals=subset[(subset.metric==metric)&(subset.method==label)]['value'].to_numpy(dtype=float)
                if not len(vals): continue
                jitter=np.random.default_rng(42+i).uniform(-.17,.17,len(vals)) if len(vals)>1 else np.zeros(1)
                ax.scatter(vals,i+jitter,s=13,facecolors='none',edgecolors='#60656b',
                           linewidths=.7,alpha=.55,zorder=3)
                ax.scatter(np.median(vals),i,marker='|',s=155,color='#e88525',linewidths=1.4,zorder=4)
            ax.set(title=title,xlabel='R² (%)')
            ax.grid(axis='x',color='#dfe2e5',alpha=.75,linewidth=.7)
            ax.tick_params(axis='y',length=0,pad=6)
            ax.spines[['top','right','left']].set_visible(False)
        axes[0].set_yticks(range(len(labels)),[display_labels.get(label,label) for label in labels],fontsize=9)
        axes[0].set_ylim(len(labels)-.48,-.52)
        for tick,method in zip(axes[0].get_yticklabels(),labels):
            if method.startswith('Soft '):
                tick.set_color('#b62624')
        fig.suptitle(rat.capitalize(),fontsize=15,y=.95)
        fig.legend(handles=[
            Line2D([],[],marker='o',color='#60656b',markerfacecolor='none',linestyle='none',label='Individual comparison'),
            Line2D([],[],marker='|',color='#e88525',linestyle='none',markersize=13,label='Median'),
        ],loc='lower center',bbox_to_anchor=(.62,.045),ncol=2,frameon=False)
        for ext in ('png','pdf'):
            save_plot(fig,out4/f'ED4_{rat.upper()}_CONSISTENCY.{ext}',dpi=220,
                      bbox_inches='tight',facecolor='white')
        plt.close(fig)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(OUT/'campaign.lock',timeout=0):
        state=dict(status='queued',pid=os.getpid(),total=444,completed=0,reused=36,current=None,updated=now())
        atomic_json(OUT/'campaign_state.json',state)
        try:
            while True:
                prior=json.loads(PRIOR.read_text(encoding='utf-8'))
                if prior['status']=='complete':break
                if prior['status']!='running' or not psutil.pid_exists(prior['pid']):
                    raise RuntimeError(f'Previous full-recording campaign failed: {prior}')
                time.sleep(5)
            estimated_time()
            state['status']='running'
            for rat in RATS:
                all_folds=prepare(rat)
                for seed in SEEDS:
                    for mode in MODES:
                        for arch in ARCHES:
                            for fold in FOLDS:
                                current=dict(rat=rat,seed=seed,mode=mode,architecture=arch,fold=fold)
                                state.update(current=current,updated=now())
                                atomic_json(OUT/'campaign_state.json',state)
                                prepared=all_folds[fold]
                                saved=reuse(rat,seed,mode,arch,fold,prepared)
                                reused=rat=='achilles' and seed in PREVIOUS
                                if saved is None:
                                    if reused: raise RuntimeError(f'Missing original Achilles fit: {current}')
                                    print(f'START {state["completed"]+1}/444 {current}',flush=True)
                                    def no_historical_baseline(*args): return {},[],[]
                                    with patch.multiple(sampling,OUTPUT=OUT/'fits'/rat,standard_result=no_historical_baseline):
                                        sampling.train_cell(prepared,seed,fold,mode,arch,10,10000)
                                    if reuse(rat,seed,mode,arch,fold,prepared) is None:
                                        raise RuntimeError(f'Fit failed verification: {current}')
                                if not reused:
                                    state.update(completed=state['completed']+1,updated=now())
                                    atomic_json(OUT/'campaign_state.json',state)
                del all_folds
            state.update(status='statistics',current=None,updated=now())
            atomic_json(OUT/'campaign_state.json',state)
            blockers=compute_statistics()
            atomic_json(OUT/'campaign_state.json',dict(state,status='partial' if blockers else 'complete',
                        blockers=len(blockers),updated=now()))
        except BaseException as error:
            atomic_json(OUT/'campaign_state.json',dict(state,status='failed',error=repr(error),updated=now()))
            raise


if __name__=='__main__':
    main()
