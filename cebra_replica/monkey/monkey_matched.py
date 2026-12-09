"""Score frozen 3H fits on common supports and render paired 3I traces."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score

from cebra_replica.monkey.score_plot_figure3h_soft_matched import knn, TASKS, DIMS, SEEDS
from user_soft.data import sha256
from user_soft.rat_runner import atomic_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figura_3/verifica_e_tracce"
CASE={'position':'position_xy','direction':'direction','ap':'passive'}
MODELS=('CEBRA','Soft CNN','Soft Transformer')
COLORS={'Observed':'#202020','CEBRA':'#7662a7','Soft CNN':'#376a9b','Soft Transformer':'#bd4a3c',
        'Soft Full':'#376a9b','Soft Reduced':'#c86127'}
TRACE_DIM=16
TRACE_SEED=42


def parse_output_dir(description: str) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=OUT, help="directory for generated results")
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def load(task,model,dim,seed,split):
    if model=='CEBRA':
        folder=ROOT/'results/monkey_figure3_paper_v1/stage02_embedding_heldout'/task/f'dim_{dim}/seed_{seed}'/split
        path=folder/'embedding_and_trials.npz'
        evidence=folder/'EMBEDDING_PROVENANCE.json'
        expected=read(evidence)['embedding_sha256']
    else:
        arch=model.split()[-1].lower()
        folder=ROOT/'results'/TASKS[task]/'stage02_embedding'/arch/f'dim_{dim}/seed_{seed}'
        path=folder/f'{split}_embedding.npz'
        evidence=ROOT/'results/monkey_fig3h_soft_matched_decoding_v1'/task/arch/f'dim_{dim}/seed_{seed}/RESULT.json'
        expected=read(evidence)['source_sha256'][split]
    digest=sha256(path)
    assert digest==expected,path
    with np.load(path,allow_pickle=False) as archive:
        mask=archive['valid_mask'].astype(bool)
        d={k:archive[k][mask] for k in ('embedding_raw','trial_id','time_id','position_xy','direction','passive')}
    ids=(d['trial_id'].astype(np.int64)<<32)+d['time_id'].astype(np.int64)
    assert len(np.unique(ids))==len(ids) and d['embedding_raw'].shape==(len(ids),dim)
    assert np.isfinite(d['embedding_raw']).all()
    return dict(d,id=ids),dict(path=relative(path),sha256=digest,manifest=relative(evidence))


def matched(task,dim,seed,split):
    arrays={}
    sources={}
    for model in MODELS:
        arrays[model],sources[model]=load(task,model,dim,seed,split)
    ids=arrays[MODELS[0]]['id']
    for d in arrays.values():
        ids=np.intersect1d(ids,d['id'])
    assert len(ids)>36
    for model,d in arrays.items():
        order=np.argsort(d['id'])
        ix=order[np.searchsorted(d['id'][order],ids)]
        arrays[model]={k:v[ix] for k,v in d.items()}
        np.testing.assert_array_equal(arrays[model]['id'],ids)
        for key in ('trial_id','time_id','direction','passive'):
            np.testing.assert_array_equal(arrays[model][key],arrays[MODELS[0]][key])
        np.testing.assert_allclose(arrays[model]['position_xy'],arrays[MODELS[0]]['position_xy'],rtol=0,atol=2e-6)
    return arrays,sources,dict(n_rows=len(ids),n_trials=len(np.unique(arrays[MODELS[0]]['trial_id'])),
        matched_trial_time_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())


def choose_trials(frame):
    truth=frame[frame.model.eq(frame.model.iloc[0])]
    normalized=[]
    for direction,group in truth.groupby('direction'):
        candidates=[]
        for trial,rows in group.groupby('trial_id'):
            valid=np.sort(rows.time_ms.to_numpy())
            assert np.all(np.diff(valid)==1)
            candidates.append((int(trial),len(valid)))
        median=np.median([n for _,n in candidates])
        candidate=min(candidates,key=lambda x:(abs(x[1]-median),x[0]))
        normalized.append((int(direction),candidate[0]))
    assert len(normalized)==8
    return normalized


def trace_plot(frame, stem, output_dir):
    trials=choose_trials(frame)
    d=frame[frame.trial_id.isin([t for _,t in trials])]
    xlim=(min(d.x_cm.min(),d.predicted_x_cm.min()),max(d.x_cm.max(),d.predicted_x_cm.max()))
    ylim=(min(d.y_cm.min(),d.predicted_y_cm.min()),max(d.y_cm.max(),d.predicted_y_cm.max()))
    fig,axes=plt.subplots(2,4,figsize=(11.5,6.2),layout='constrained',sharex=True,sharey=True)
    for i,((direction,trial),ax) in enumerate(zip(trials,axes.flat)):
        by_trial=d[d.trial_id.eq(trial)]
        observed=by_trial[by_trial.model.eq(by_trial.model.iloc[0])].sort_values('time_ms')
        ax.plot(observed.x_cm,observed.y_cm,color=COLORS['Observed'],label='Observed',lw=1.6)
        ax.scatter(observed.x_cm.iloc[0],observed.y_cm.iloc[0],s=12,color=COLORS['Observed'],zorder=4)
        for method,rows in by_trial.groupby('model',sort=False):
            rows=rows.sort_values('time_ms')
            ax.plot(rows.predicted_x_cm,rows.predicted_y_cm,color=COLORS[method],lw=1.2,
                    ls='--' if method=='CEBRA' else '-',label=method)
        ax.set(title=f'{direction*45}°',xlim=xlim,ylim=ylim,aspect='equal')
        if i>=4: ax.set_xlabel('Position X (cm)')
        if i%4==0: ax.set_ylabel('Position Y (cm)')
        ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=len(labels),frameon=False,loc='outside lower center')
    for ext in ('png','pdf'):
        fig.savefig(output_dir / f'{stem}.{ext}',dpi=180)
    plt.close(fig)
    return trials


def trajectory_frame(test,pred,label):
    return pd.DataFrame(dict(model=label,trial_id=test['trial_id'],time_ms=test['time_id'],direction=test['direction'],
        x_cm=test['position_xy'][:,0],y_cm=test['position_xy'][:,1],predicted_x_cm=pred[:,0],predicted_y_cm=pred[:,1]))


def draw_scores(frame, output_dir):
    fig,axes=plt.subplots(1,3,figsize=(11.3,4),layout='constrained')
    names={'position':('Position','Position R² (%)'),'direction':('Direction','Accuracy (%)'),
           'ap':('Active / Passive','Accuracy (%)')}
    for ax,(task,(name,ylabel)) in zip(axes,names.items()):
        g=frame[frame.task.eq(task)]
        for index,model in enumerate(MODELS):
            for j,dim in enumerate(DIMS):
                points=g.loc[g.model.eq(model)&g.dimension.eq(dim),'score'].to_numpy()*100
                xpos=j+(index-1)*.20
                ax.scatter(xpos+np.linspace(-.035,.035,len(points)),points,s=17,facecolors='none',edgecolors=COLORS[model],
                           label=model if j==0 else None)
                ax.scatter(xpos,np.median(points),marker='_',s=110,color='#d78531')
        ax.set(title=name,xticks=range(len(DIMS)),xticklabels=DIMS,xlabel='Embedding dimension',ylabel=ylabel)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    a,b=axes[0].get_legend_handles_labels()
    fig.legend(a,b,ncols=3,loc='outside lower center',frameon=False)
    for ext in ('png','pdf'):
        fig.savefig(output_dir / f'FIGURE_3H_COMMON_SUPPORT.{ext}',dpi=180)
    plt.close(fig)


def run(output_dir):
    torch.set_num_threads(2)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    output=[]
    parents=[]
    grid=list(itertools.product(TASKS,DIMS,SEEDS))
    first=('position',TRACE_DIM,TRACE_SEED)
    grid.remove(first)
    grid.insert(0,first)
    for task,dim,seed in grid:
        train,tr_src,tr_info=matched(task,dim,seed,'train')
        test,te_src,te_info=matched(task,dim,seed,'test')
        a=train[MODELS[0]]
        b=test[MODELS[0]]
        assert not np.intersect1d(a['id'],b['id']).size
        assert not np.intersect1d(a['trial_id'],b['trial_id']).size
        traces=[]
        field=CASE[task]
        for model in MODELS:
            truth=test[model][field]
            pred=knn(train[model]['embedding_raw'],test[model]['embedding_raw'],train[model][field],device)
            if task=='position':
                score=float(r2_score(truth,pred))
                secondary=float(np.median(np.linalg.norm(truth-pred,axis=1)))
                diagnostic='position_error_cm'
            else:
                score=float(accuracy_score(truth,pred))
                secondary=float(balanced_accuracy_score(truth,pred))
                diagnostic='balanced_accuracy'
            output.append(dict(task=task,model=model,dimension=dim,seed=seed,
                score=score,primary='position_xy_r2' if task=='position' else 'accuracy',diagnostic=diagnostic,secondary=secondary,
                train_rows=tr_info['n_rows'],test_rows=te_info['n_rows'],test_trials=te_info['n_trials']))
            if (task,dim,seed)==first:
                traces.append(trajectory_frame(test[model],pred,model))
        if traces:
            f=pd.concat(traces,ignore_index=True)
            selected=trace_plot(f, 'FIGURE_3I_POSITION_XY_MATCHED', output_dir)
            f.to_csv(output_dir / 'FIGURE_3I_POINTS.csv',index=False)
            atomic_json(output_dir / 'FIGURE_3I_MANIFEST.json',dict(seed=seed,dimension=dim,encoder_fits=0,decoder='cosine kNN36',
                trial_selection='Within direction, median available segment length; tie: earliest trial ID',
                displayed_trials=[dict(direction=dr,trial_id=tr) for dr,tr in selected],test=te_info,train=tr_info,
                sources={'train':tr_src,'test':te_src}))
        parents.append(dict(task=task,dimension=dim,seed=seed,train=tr_info,test=te_info,
            train_sources=tr_src,test_sources=te_src))
        print(f'{len(parents)}/{len(grid)} {task} {dim}D seed {seed}: {te_info["n_rows"]} test windows',flush=True)
    f=pd.DataFrame(output)
    assert len(f)==225 and not f.duplicated(['task','model','dimension','seed']).any()
    f.to_csv(output_dir / 'FIGURE_3H_MATCHED_SCORES.csv',index=False)
    summary=f.groupby(['task','model','dimension']).score.agg(median='median',
        q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75),n='size')
    summary.to_csv(output_dir / 'FIGURE_3H_MATCHED_SUMMARY.csv')
    draw_scores(f, output_dir)
    atomic_json(output_dir / 'FIGURE_3H_MANIFEST.json',dict(status='complete',encoder_fits=0,decoder='uniform cosine kNN36 train only',
        evaluation='held-out test, exact common trial ID and time ID among the three methods',
        grid=parents,device=str(device)))

def main():
    run(parse_output_dir(__doc__))


if __name__ == "__main__":
    main()
