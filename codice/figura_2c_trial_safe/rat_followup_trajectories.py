"""Use the final frozen rat fits on one pre-specified held-out trial per rat."""
from __future__ import annotations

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

from user_soft.data import load_official_splits, sha256
from user_soft.rat_runner import atomic_json
from cebra_replica.rat_rebuild_1e_ed4_metrics_10seed import KS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/stime_condivise_1e_ext4_2d/full_definitiva'
HERE=OUT/'followup_rats'
DEVICE=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
SPLITS=('train','valid','test')
SEED=42
FOLD=0
RATS=('achilles','buddy','cicero','gatsby')
LABELS={'direction_position':'Position + Direction','time_soft':'Time','time_behavior_soft':'Hybrid'}
REFERENCES={
    'direction_position':'CEBRA behavior (position + direction)',
    'time_soft':'CEBRA time',
    'time_behavior_soft':'CEBRA time + position + direction',
}
MODES=list(REFERENCES)
ARCHITECTURES=('cnn','transformer')


def file_digest(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()


def method_name(mode,arch,arm):
    encoder='CNN' if arch=='cnn' else 'Transformer'
    return f'Soft {encoder} | {LABELS[mode]} | {arm}'


def load_source(method,source,official_split):
    path=ROOT/source['path']
    digest=sha256(path)
    if digest!=source['sha256']:
        raise ValueError(f'Embedding hash mismatch: {path}')
    with np.load(path,allow_pickle=False) as archive:
        ids=np.asarray(archive['source_id'],dtype=np.int64)
        if method=='conv-piVAE q(z|x)':
            key='z_mean_raw'
            metadata='u'
        elif method in ('UMAP','t-SNE','PCA'):
            key='embedding_raw'
            metadata='behavior'
        elif method.startswith('Soft'):
            key='embedding_unit' if 'embedding_unit' in archive else 'embedding'
            metadata='behavior'
        else:
            key='embedding'
            metadata='behavior'
        mask=archive['valid_mask'].astype(bool) if key=='embedding_raw' else np.ones(len(ids),dtype=bool)
        z=np.asarray(archive[key],dtype=np.float32)[mask]
        ids=ids[mask]
        lookup={v:i for i,v in enumerate(official_split.source_id)}
        ordered=np.asarray([lookup[i] for i in ids])
        y=official_split.behavior[ordered]
        if metadata in archive:
            np.testing.assert_array_equal(y,archive[metadata][mask])
    if len(z)!=len(ids) or len(np.unique(ids))!=len(ids) or not np.isfinite(z).all():
        raise ValueError(f'Invalid embeddings: {path}')
    return z,y,ids,source['path'],digest


def entries(rat):
    official=load_official_splits(ROOT,rat,FOLD)
    all_records=json.loads((OUT/'DECODING_PROVENANCE.json').read_text(encoding='utf-8'))
    records=[r for r in all_records if (r['rat'],r['seed'],r['fold'])==(rat,SEED,FOLD)]
    if not records:
        raise ValueError(f'No frozen decoding sources for {rat}')
    items={r['method']:{s:load_source(r['method'],r['inputs'][s],official[s]) for s in SPLITS}
           for r in records}
    aligned,ids={},{}
    for s in SPLITS:
        seq=[value[s][2] for value in items.values()]
        keep=seq[0]
        for arr in seq[1:]:
            keep=np.intersect1d(keep,arr)
        ids[s]=keep
        assert all(r['support'][s]['rows']==len(keep) and
                   r['support'][s]['sha256']==file_digest(keep) for r in records)
        aligned[s]={}
        for name,value in items.items():
            z,y,original_ids,*_=value[s]
            order=np.argsort(original_ids)
            take=order[np.searchsorted(original_ids[order],keep)]
            np.testing.assert_array_equal(original_ids[take],keep)
            aligned[s][name]=(z[take],y[take])
    return official,items,aligned,ids


def select_trial(official_test,test_ids):
    index={v:i for i,v in enumerate(official_test.source_id)}
    rows=np.asarray([index[x] for x in test_ids])
    trials=official_test.trial_id[rows]
    stamps=official_test.time_id[rows]
    options=[]
    for trial in np.unique(trials):
        local=np.flatnonzero(trials==trial)
        cuts=np.r_[0,np.flatnonzero(np.diff(stamps[local])!=1)+1,len(local)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            options.append((int(trial),local[a:b]))
    median=np.median([len(ix) for _,ix in options])
    trial,keep=min(options,key=lambda item:(abs(len(item[1])-median),test_ids[item[1][0]]))
    return trial,keep,stamps[keep],len(options)


@torch.inference_mode()
def predict(train,test,k_pos,k_dir):
    x=torch.nn.functional.normalize(torch.as_tensor(train[0],device=DEVICE),dim=1)
    q=torch.nn.functional.normalize(torch.as_tensor(test[0],device=DEVICE),dim=1)
    neighbors=np.concatenate([(b@x.T).topk(max(KS),dim=1).indices.cpu().numpy() for b in q.split(256)])
    y=train[1]
    direction=y[:,1:].argmax(1)
    return y[neighbors[:,:k_pos],0].mean(1),(direction[neighbors[:,:k_dir]].sum(1)>k_dir/2).astype(int)


def draw(frame,name):
    fig,axes=plt.subplots(2,3,figsize=(11.5,5.3),sharey=True,layout='constrained')
    styles={'Observed':('#171717','-',1.6),'CEBRA':('#7a6bb2','--',1.25),'Soft Full':('#2e669a','-',1.25),
            'Soft Reduced':('#c86127','-',1.25)}
    for row,arch in enumerate(ARCHITECTURES):
        for col,mode in enumerate(MODES):
            ax=axes[row,col]
            records=frame[(frame.target==mode)&(frame.encoder==arch)]
            for label,(color,style,width) in styles.items():
                points=records[records.series.eq('CEBRA' if label=='Observed' else label)]
                if points.empty:
                    continue
                axis='observed_position_cm' if label=='Observed' else 'predicted_position_cm'
                ax.plot(points.time_s,points[axis],color=color,ls=style,lw=width,label=label)
            ax.set(title=f'{arch.upper() if arch=="cnn" else "Transformer"} / {LABELS[mode]}',ylim=(0,160))
            if row==1: ax.set_xlabel('Time (s)')
            if col==0: ax.set_ylabel('Position (cm)')
            ax.spines[['top','right']].set_visible(False)
    handles={}
    for ax in axes.flat:
        h,l=ax.get_legend_handles_labels()
        handles.update(zip(l,h))
    fig.legend(handles.values(),handles.keys(),loc='outside lower center',ncols=4,frameon=False)
    fig.suptitle(name.capitalize())
    for ext in ('png','pdf'):
        fig.savefig(HERE/'trajectories'/f'FIGURE_2D_TRACE_{name.upper()}.{ext}',dpi=180)
    plt.close(fig)


def run():
    from sklearn.metrics import balanced_accuracy_score
    torch.set_num_threads(2)
    folder=HERE/'trajectories'
    folder.mkdir(exist_ok=True)
    stats=pd.read_csv(OUT/'DECODING_FINAL.csv').query('seed==@SEED and fold==@FOLD')
    rows=[]
    provenance=[]
    for rat in RATS:
        official,items,aligned,ids=entries(rat)
        trial,keep,stamps,nsegments=select_trial(official['test'],ids['test'])
        # Select the segment by source IDs and trial lengths before reading predictions.
        r=[]
        check={}
        for mode,arch in itertools.product(MODES,ARCHITECTURES):
            methods=[('CEBRA',REFERENCES[mode]),('Soft Full',method_name(mode,arch,'Full'))]
            if mode!='direction_position':
                methods.append(('Soft Reduced',method_name(mode,arch,'Reduced')))
            for series,name in methods:
                score=stats[(stats.rat==rat)&(stats.method==name)].iloc[0]
                kp,kd=int(score.k_position),int(score.k_direction)
                if name not in check:
                    test=aligned['test'][name]
                    true=test[1]
                    x,d=predict(aligned['train'][name],test,kp,kd)
                    assert np.isclose(np.median(np.abs(x-true[:,0]))*100,score.position_error_cm,atol=.02)
                    assert np.isclose(balanced_accuracy_score(true[:,1:].argmax(1),d),score.direction_bacc,atol=.002)
                    check[name]=(x,d,true)
                x,d,true=check[name]
                for i,t in zip(keep,stamps):
                    r.append(dict(rat=rat,seed=SEED,fold=FOLD,split='test',trial_id=trial,
                        source_id=int(ids['test'][i]),time_id=int(t),time_s=(t-stamps[0])*.025,
                        target=mode,encoder=arch,series=series,method=name,k_position=kp,k_direction=kd,
                        observed_position_cm=float(true[i,0])*100,predicted_position_cm=float(x[i])*100,
                        observed_direction=int(true[i,1:].argmax()),predicted_direction=int(d[i])))
        rows.extend(r)
        draw(pd.DataFrame(r),rat)
        provenance.append(dict(rat=rat,trial_id=trial,n_points=len(keep),segments_considered=nsegments,
            source_id=ids['test'][keep].tolist(),whole_test_metrics_verified=len(check),
            support_sha256={s:file_digest(ix) for s,ix in ids.items()},
            sources={name:{s:dict(path=d[s][3],sha256=d[s][4]) for s in SPLITS}
                     for name,d in items.items() if name in check}))
        print(f'{rat}: trial {trial}, {len(keep)} points, {len(check)} frozen fits',flush=True)
    pd.DataFrame(rows).to_csv(folder/'TRAJECTORIES.csv',index=False)
    atomic_json(folder/'MANIFEST.json',dict(seed=SEED,fold=FOLD,split='test',bin_seconds=.025,encoder_fits=0,
        decoder='Final Figure 2D frozen cosine kNN selection on VALID, trained on TRAIN',
        selection='Common supported contiguous TEST segment nearest median length; tie: earliest source_id',
        official_decoder_table_sha256=sha256(OUT/'DECODING_FINAL.csv'),rats=provenance))


if __name__=='__main__':
    run()
