"""EXT8f kNN scores on common trial and time support, with frozen encoders."""
from __future__ import annotations

import hashlib
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score

from cebra_replica.monkey.monkey_matched import (
    COLORS, DIMS, MODELS, ROOT, SEEDS, knn, parse_output_dir, read, relative,
)
from user_soft.data import sha256
from user_soft.rat_runner import atomic_json

TASKS={'ap_pos':('ap+position','position_xy'),'ap_direction':('ap+direction','direction_active_passive')}


def load(task,model,dim,seed,split):
    rel=f'dim_{dim}/seed_{seed}'
    if model=='CEBRA':
        folder=ROOT/'results/monkey_extended8_paper_v1/stage02_embedding_heldout'/task/rel/split
        path=folder/'embedding_and_trials.npz'
        evidence=folder/'EMBEDDING_PROVENANCE.json'
        digest=read(evidence)['embedding_sha256']
        key='embedding_raw'
    else:
        stem,_=TASKS[task]
        arc=model.split()[-1].lower()
        folder=ROOT/'results/monkey_ed8_soft_matched_v1/fits/all_train'/stem/'shuffle_None'/arc/rel
        path=folder/f'embedding_{split}.npz'
        evidence=folder/'manifest.json'
        manifest=read(evidence)
        assert manifest['actual_updates']==10000
        digest=manifest['artifacts'][path.name]
        key='embedding'
    assert sha256(path)==digest
    with np.load(path,allow_pickle=False) as a:
        z=a[key]
        trial=a['trial_id']
        t=a['time_id']
        y=a[TASKS[task][1]]
        keep=a['valid_mask'].astype(bool)
        if key=='embedding':
            np.testing.assert_array_equal(np.flatnonzero(keep),a['row_index'])
        else:
            z,trial,t,y=(x[keep] for x in (z,trial,t,y))
    ids=(trial.astype(np.int64)<<32)+t.astype(np.int64)
    assert len(np.unique(ids))==len(ids) and z.shape==(len(ids),dim) and np.isfinite(z).all()
    return (ids,z,y),dict(path=relative(path),sha256=digest,manifest=relative(evidence))


def matched(task,dim,seed,split):
    values=dict((m,load(task,m,dim,seed,split)) for m in MODELS)
    ids=values[MODELS[0]][0][0]
    for (j,_,_),_ in values.values():
        ids=np.intersect1d(ids,j)
    assert len(ids)>36
    aligned={}
    for m,((j,z,y),_) in values.items():
        order=np.argsort(j)
        ix=order[np.searchsorted(j[order],ids)]
        np.testing.assert_array_equal(j[ix],ids)
        aligned[m]=(z[ix],y[ix])
        np.testing.assert_allclose(y[ix],aligned[MODELS[0]][1],rtol=0,atol=2e-6)
    return aligned,ids,dict(support_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
        n_rows=len(ids),n_trials=len(np.unique(ids>>32)),sources={m:v[1] for m,v in values.items()})


def plot(frame, output_dir):
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,task,title,unit in zip(axes,TASKS,('Position','Direction × condition'),('Position R² (%)','Accuracy (%)')):
        for i,model in enumerate(MODELS):
            for j,d in enumerate(DIMS):
                y=100*frame.loc[frame.task.eq(task)&frame.model.eq(model)&frame.dimension.eq(d),'score']
                x=j+(i-1)*.19
                ax.scatter(x+np.linspace(-.04,.04,len(y)),y,facecolors='none',edgecolors=COLORS[model],s=20,label=model if j==0 else None)
                ax.scatter(x,np.median(y),marker='_',s=110,color='#d78531')
        ax.set(title=title,xticks=range(5),xticklabels=DIMS,xlabel='Embedding dimension',ylabel=unit)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,ncols=3,loc='outside lower center',frameon=False)
    for ext in ('png','pdf'):
        fig.savefig(output_dir / f'EXT8F_COMMON_SUPPORT.{ext}',dpi=180)
    plt.close(fig)


def run(output_dir):
    torch.set_num_threads(2)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    output,parents=[],[]
    for task,dim,seed in itertools.product(TASKS,DIMS,SEEDS):
        tr,a,tr_record=matched(task,dim,seed,'train')
        te,b,te_record=matched(task,dim,seed,'test')
        assert not np.intersect1d(a>>32,b>>32).size
        for model in MODELS:
            pred=knn(tr[model][0],te[model][0],tr[model][1],device)
            true=te[model][1]
            score=(r2_score(true,pred) if task=='ap_pos' else accuracy_score(true,pred))
            secondary=(np.median(np.linalg.norm(true-pred,axis=1)) if task=='ap_pos'
                       else balanced_accuracy_score(true,pred))
            output.append(dict(task=task,model=model,dimension=dim,seed=seed,score=score,
                secondary=secondary,secondary_metric='position_error_cm' if task=='ap_pos' else 'balanced_accuracy',
                train_rows=len(a),test_rows=len(b),test_trials=te_record['n_trials']))
        parents.append(dict(task=task,dim=dim,seed=seed,train=tr_record,test=te_record))
        print(f'{len(parents)}/50 {task} {dim}D seed {seed}: {len(b)} test windows',flush=True)
    table=pd.DataFrame(output)
    assert len(table)==150 and not table.duplicated(['task','model','dimension','seed']).any()
    table.to_csv(output_dir / 'EXT8F_MATCHED_SCORES.csv',index=False)
    table.groupby(['task','model','dimension']).score.agg(median='median',
        q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75),n='size').to_csv(output_dir / 'EXT8F_MATCHED_SUMMARY.csv')
    plot(table, output_dir)
    atomic_json(output_dir / 'EXT8F_MATCHED_MANIFEST.json',dict(status='complete',encoder_fits=0,decoder='cosine kNN36',
        evaluation='TRAIN fit, common held-out TEST trial_id and time_id',grid=parents))

def main():
    run(parse_output_dir(__doc__))


if __name__ == "__main__":
    main()
