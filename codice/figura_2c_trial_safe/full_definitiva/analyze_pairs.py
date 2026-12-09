"""Evaluate and pair the frozen Full and Reduced rat embeddings."""
from __future__ import annotations

import hashlib
import itertools
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .run_full_definitiva import (
    ROOT, OUT, MANIFEST, STATE, SPLITS, MODELS, DEVICE, read, local, sha256,
    original, reduced, metrics, full_folder,
)
from user_soft.rat_runner import atomic_json, now
from user_soft.data import load_official_splits

PLOTS=OUT/'plots'
LABELS={'direction_position':'Position + Direction','time_soft':'Time','time_behavior_soft':'Hybrid'}
KEYS=['rat','seed','fold','mode','architecture']
MEASURES=['position_error_cm','direction_bacc']
BASE_DIR=ROOT/'results/stime_condivise_1e_ext4_2d/seed_extension_10seed/run_001'
BASELINES=[x for x in metrics.METHODS if x[1]!='soft']
KS=metrics.KS


def export(frame,name):
    temp=OUT/f'{name}.partial'
    frame.to_csv(temp,index=False)
    temp.replace(OUT/name)


def fit_sources(manifest,require_complete):
    cells={}
    for c in manifest['cells']:
        key=tuple(c[k] for k in KEYS)
        full=c['full']
        if full is None:
            rat,seed,fold,mode,arch=key
            folder=full_folder(rat,seed,mode,arch,fold,OUT/'new_full')
            if (folder/'FIT.json').exists():
                info=read(folder/'FIT.json')
                assert info['steps']==10000
                full=dict(folder=local(folder),embedding_sha256=info['embedding_sha256'])
            elif require_complete:
                raise RuntimeError(f'Missing completed Full fit: {key}')
        cells[key]={'Full':full,'Reduced':c['reduced']}
    return cells


def sources_for_split(entry,split,prepared):
    folder=ROOT/entry['folder']
    path=folder/f'{split}_embedding.npz'
    digest=sha256(path)
    assert digest==entry['embedding_sha256'][split],path
    with np.load(path,allow_pickle=False) as a:
        z=a['embedding_unit'] if 'embedding_unit' in a else a['embedding']
        ids=a['source_id']
        np.testing.assert_array_equal(ids,prepared['source_id'].numpy())
    return z.astype(np.float32),prepared['behavior'].numpy(),ids,local(path),digest


def common_rows(sources):
    ids=sources[0][2]
    for source in sources[1:]:
        ids=np.intersect1d(ids,source[2])
    if len(ids)<max(KS)+1:
        raise ValueError('Common source_id support is too small')
    outputs=[]
    for z,y,source_ids,*_ in sources:
        order=np.argsort(source_ids)
        selected=order[np.searchsorted(source_ids[order],ids)]
        np.testing.assert_array_equal(source_ids[selected],ids)
        outputs.append((z[selected],y[selected]))
    for _,y in outputs:
        np.testing.assert_array_equal(y,outputs[0][1])
    return outputs,ids


@torch.inference_mode()
def decode(train,valid,test):
    train_z=torch.nn.functional.normalize(torch.as_tensor(train[0],device=DEVICE),dim=1)
    train_y=train[1]
    direction=train_y[:,1:].argmax(1)
    def nearest(embedding):
        q=torch.nn.functional.normalize(torch.as_tensor(embedding,device=DEVICE),dim=1)
        return np.concatenate([torch.topk(chunk@train_z.T,max(KS),dim=1).indices.cpu().numpy() for chunk in q.split(256)])

    def position_error(ix,y,k):
        pos=train_y[ix[:,:k],0].mean(1)
        return float(np.median(np.abs(pos-y[:,0]))*100)

    def direction_accuracy(ix,y,k):
        pred=(direction[ix[:,:k]].sum(1)>k/2).astype(int)
        return float(balanced_accuracy_score(y[:,1:].argmax(1),pred))

    valid_ix=nearest(valid[0])
    errors={k:position_error(valid_ix,valid[1],k) for k in KS}
    accuracies={k:direction_accuracy(valid_ix,valid[1],k) for k in KS}
    kp=min(KS,key=errors.get)
    kd=max(KS,key=accuracies.get)
    test_ix=nearest(test[0])
    return dict(k_position=kp,k_direction=kd,valid_position_error_cm=errors[kp],
        valid_direction_bacc=accuracies[kd],position_error_cm=position_error(test_ix,test[1],kp),
        direction_bacc=direction_accuracy(test_ix,test[1],kd))


def method_name(mode,arch,arm):
    return f'Soft {arch.upper() if arch=="cnn" else arch.title()} | {LABELS[mode]} | {arm}'


def final_decoding(cells):
    result=[]
    evidence=[]
    for rat in reduced.RATS:
        folds,_=original.prepare_folds(rat)
        for fold,seed in itertools.product(original.FOLDS,original.SEEDS):
            entries=[]
            for mode,arch in itertools.product(LABELS,reduced.ARCHES):
                for arm,source in cells[rat,seed,fold,mode,arch].items():
                    if source is not None:
                        data={s:sources_for_split(source,s,folds[fold][s]) for s in SPLITS}
                        entries.append((dict(rat=rat,seed=seed,fold=fold,mode=mode,architecture=arch,
                            arm=arm,method=method_name(mode,arch,arm)),data))
            for method,kind,variant in BASELINES:
                if method=='conv-piVAE q(z|x,u)' or (variant=='pca' and seed!=42):
                    continue
                data={s:metrics.resolve(kind,variant,rat,fold,seed,s) for s in SPLITS}
                entries.append((dict(rat=rat,seed=seed,fold=fold,mode='baseline',architecture=kind,arm='Reference',
                    method=method),data))
            aligned={}
            support={}
            for s in SPLITS:
                aligned[s],ids=common_rows([d[s] for _,d in entries])
                support[s]=dict(rows=len(ids),sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
            for i,(ident,data) in enumerate(entries):
                values=decode(*(aligned[s][i] for s in SPLITS))
                result.append(dict(ident,split='test',**values,
                    **{f'{s}_rows':support[s]['rows'] for s in SPLITS},update=10000 if ident['mode']!='baseline' else None))
                evidence.append(dict(ident,support=support,inputs={s:dict(path=data[s][3],sha256=data[s][4]) for s in SPLITS}))
        print(f'2D decoding complete: {rat}',flush=True)
    table=pd.DataFrame(result)
    export(table,'DECODING_FINAL.csv')
    atomic_json(OUT/'DECODING_PROVENANCE.json',evidence)
    paired=pair(table[table['mode'].isin(MODELS_mode())],KEYS,MEASURES)
    export(paired,'DECODING_PAIRED.csv')
    return table,paired


def MODELS_mode():
    return tuple(dict.fromkeys(mode for mode,_ in MODELS))


def pair(frame,keys,fields):
    core=frame.loc[frame.arm.eq('Full'),keys+fields]
    other=frame.loc[frame.arm.eq('Reduced'),keys+fields]
    pairs=core.merge(other,on=keys,suffixes=('_full','_reduced'),validate='one_to_one')
    for field in fields:
        pairs[f'{field}_reduced_minus_full']=pairs[f'{field}_reduced']-pairs[f'{field}_full']
    return pairs


def full_consistency(cells):
    inter=[]
    intra=[]
    gaps=[]
    labels={(rat,fold):load_official_splits(ROOT,rat,fold)['train'].behavior
            for rat,fold in itertools.product(reduced.RATS,original.FOLDS)}
    for mode,arch in MODELS:
        for fold in original.FOLDS:
            matrices={}
            means={}
            for rat,seed in itertools.product(reduced.RATS,original.SEEDS):
                entry=cells[rat,seed,fold,mode,arch]['Full']
                if not entry:
                    continue
                path=ROOT/entry['folder']/'train_embedding.npz'
                assert sha256(path)==entry['embedding_sha256']['train'],path
                with np.load(path,allow_pickle=False) as a:
                    z=a['embedding_unit']
                    ids=a['source_id']
                    if 'behavior' in a:
                        y=a['behavior']
                    else:
                        rp=ROOT/cells[rat,seed,fold,mode,arch]['Reduced']['folder']/'train_embedding.npz'
                        with np.load(rp,allow_pickle=False) as r:
                            np.testing.assert_array_equal(ids,r['source_id'])
                            y=labels[rat,fold]
                matrices[rat,seed]=(z,ids)
                means[rat,seed],missing=metrics.bins(z,y,True)
                if missing and means[rat,seed] is None:
                    gaps.append(dict(rat=rat,seed=seed,fold=fold,mode=mode,architecture=arch,missing_bins=missing))
            for (rat,seed),(z,ids) in matrices.items():
                ident=dict(rat=rat,seed=seed,fold=fold,mode=mode,architecture=arch,arm='Full',
                    method=method_name(mode,arch,'Full'),split='train')
                for peer in original.SEEDS:
                    if seed!=peer and (rat,peer) in matrices:
                        peer_z,peer_ids=matrices[rat,peer]
                        np.testing.assert_array_equal(ids,peer_ids)
                        intra.append(dict(ident,peer_seed=peer,value=metrics.r2(z,peer_z)))
                for peer in reduced.RATS:
                    if rat!=peer and means.get((rat,seed)) is not None and means.get((peer,seed)) is not None:
                        inter.append(dict(ident,peer_rat=peer,value=metrics.r2(means[rat,seed],means[peer,seed])))
    atomic_json(OUT/'CONSISTENCY_BLOCKERS.json',gaps)
    return pd.DataFrame(inter),pd.DataFrame(intra)


def historical_consistency(name,peer,value):
    raw=pd.read_csv(BASE_DIR/f'{name}.csv')
    raw=raw.loc[~raw.method.str.contains('Soft .*time_',regex=True)].copy()
    raw=raw.rename(columns={value:'value'})
    raw['arm']='Reference'
    raw['mode']='baseline'
    raw['architecture']='reference'
    for arch in reduced.ARCHES:
        mask=raw.method.eq(f'Soft {arch} direction_position')
        raw.loc[mask,'mode']='direction_position'
        raw.loc[mask,'architecture']=arch
        raw.loc[mask,'arm']='Full'
        raw.loc[mask,'method']=method_name('direction_position',arch,'Full (legacy windows)')
    raw['split']='train'
    return raw[KEYS+['arm','method','split',peer,'value']]


def reduced_consistency(name,peer):
    raw=pd.read_csv(reduced.OUT/'statistics'/f'{name}.csv').rename(columns={'peer':peer})
    mapping={f'Soft {arch} {reduced.NAMES[mode]} sampling ridotto':(mode,arch) for mode,arch in MODELS}
    raw['mode']=raw.method.map(lambda x:mapping[x][0])
    raw['architecture']=raw.method.map(lambda x:mapping[x][1])
    raw['method']=[method_name(m,a,'Reduced') for m,a in zip(raw['mode'],raw.architecture)]
    return raw.assign(arm='Reduced',split='train')


def consistency(cells):
    inter,intra=full_consistency(cells)
    merged={}
    pairs={}
    for full,panel,name,peer,value in [
            (inter,'INTER','train_cross_subject_consistency','peer_rat','train_cross_subject_r2'),
            (intra,'INTRA','train_run_consistency','peer_seed','train_run_r2')]:
        all_rows=pd.concat([full,reduced_consistency(name,peer),historical_consistency(name,peer,value)],ignore_index=True)
        assert not all_rows.duplicated(KEYS+['method',peer]).any()
        export(all_rows,f'CONSISTENCY_{panel}.csv')
        paired=pair(all_rows.loc[all_rows['mode'].isin(MODELS_mode())],KEYS+[peer],['value'])
        export(paired,f'CONSISTENCY_{panel}_PAIRED.csv')
        merged[panel]=all_rows
        pairs[panel]=paired
    return merged,pairs


def efficiency(cells):
    rows=[]
    for key,arms in cells.items():
        rat,seed,fold,mode,arch=key
        if mode not in MODELS_mode() or not arms['Full']:
            continue
        full=ROOT/arms['Full']['folder']
        rd=ROOT/arms['Reduced']['folder']
        r=read(rd/'result.json')
        f=read(full/'FIT.json') if (full/'FIT.json').exists() else {}
        rc=reduced.encoder._read_checkpoint(rd/'checkpoint.pt')
        fc=reduced.encoder._read_checkpoint(full/'checkpoint.pt')
        same_stream=torch.equal(rc['batch_rng'],fc['batch_generator_rng'])
        full_seconds=f.get('fit_seconds')
        full_timing=f.get('timing_definition') if full_seconds is not None else None
        if not f:
            start=(full/'checkpoints/step_00500.pt').stat().st_mtime
            stop=(full/'checkpoints/step_10000.pt').stat().st_mtime
            if stop>start:
                full_seconds=stop-start
                full_timing='archived checkpoint elapsed from updates 500 to 10000'
        fc_count=f.get('mean_encoded_windows')
        if fc_count is None and same_stream:
            fc_count=r['candidate_slots']
        rows.append(dict(zip(KEYS,key),reduced_seconds=r['reduced_seconds'],full_seconds=full_seconds,
            reduced_timing='active updates',full_timing=full_timing,
            reduced_peak_gpu_bytes=r['peak_gpu_bytes'],full_peak_gpu_bytes=f.get('peak_gpu_bytes') if not f.get('started_at_update') else None,
            reduced_encoded_windows=r['encoded_windows'],full_encoded_windows=fc_count,
            common_pool_candidate_slots=r['candidate_slots'],final_batch_rng_equal=same_stream,
            full_count_source='instrumented' if f.get('mean_encoded_windows') is not None else
                ('same deterministic candidate pool verified by RNG' if same_stream else 'unavailable'),
            reduced_source=local(rd/'result.json'),full_source=local(full/('FIT.json' if f else 'decoding.json'))))
    frame=pd.DataFrame(rows)
    export(frame,'EFFICIENCY_PAIRED.csv')
    return frame


def save(fig,stem):
    for suffix in ('png','pdf'):
        fig.savefig(PLOTS/f'{stem}.{suffix}',dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def consistency_matrices(inter):
    inter=inter.loc[~inter.method.eq('conv-piVAE q(z|x,u)')]
    grouped=inter.groupby(['method','rat','peer_rat'],as_index=False).value.mean()
    export(grouped,'FIGURE_1E_MATRIX.csv')
    for category,view in [('references',grouped[~grouped.method.str.startswith('Soft')]),
                          ('soft',grouped[grouped.method.str.startswith('Soft') & ~grouped.method.str.contains('Reduced')])]:
        methods=list(view.method.unique())
        fig,axes=plt.subplots((len(methods)+3)//4,4,figsize=(13,3.2*((len(methods)+3)//4)),
            squeeze=False,layout='constrained')
        for ax,method in zip(axes.flat,methods):
            mat=view[view.method==method].pivot(index='rat',columns='peer_rat',values='value').reindex(
                index=reduced.RATS,columns=reduced.RATS)*100
            image=ax.imshow(mat.to_numpy(),vmin=0,vmax=100,cmap='viridis')
            ax.set(xticks=range(4),yticks=range(4),xticklabels=reduced.RATS,yticklabels=reduced.RATS,title=method.replace(' (legacy windows)', '').replace(' | Full', ''))
            ax.title.set_fontsize(9)
            ax.tick_params(labelsize=8,axis='x',labelrotation=25)
            for i,j in itertools.product(range(4),repeat=2):
                v=mat.iat[i,j]
                if np.isfinite(v):
                    ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=8,color='white' if v<55 else 'black')
        for ax in list(axes.flat)[len(methods):]:
            ax.set_visible(False)
        fig.colorbar(image,ax=list(axes.flat),label='TRAIN consistency (R² %)',shrink=.6)
        save(fig,f'FIGURE_1E_{category.upper()}')


def points_panel(groups,labels,rat,stem):
    ordering=list(dict.fromkeys(method for df,_ in groups for method in df.method))
    ordering.sort(key=lambda m:(m.startswith('Soft'),m))
    fig,axes=plt.subplots(1,len(groups),figsize=(11,max(5,.32*len(ordering)+1.4)),sharey=True,layout='constrained')
    for ax,(frame,value),label in zip(np.atleast_1d(axes),groups,labels):
        for i,method in enumerate(ordering):
            vals=frame.loc[frame.method.eq(method),value].to_numpy()
            if len(vals):
                jitter=np.random.default_rng(42+i).uniform(-.14,.14,len(vals))
                ax.scatter(vals,i+jitter,s=15,facecolors='none',edgecolors='#6a7077',linewidths=.65)
                ax.scatter(np.median(vals),i,marker='|',s=130,color='#e88525')
        ax.set(xlabel=label,yticks=range(len(ordering)),yticklabels=[m.replace(' (legacy windows)', '').replace(' | Full', '') for m in ordering],ylim=(len(ordering)-.5,-.5))
        ax.grid(axis='x',alpha=.2)
    for tick in np.atleast_1d(axes)[0].get_yticklabels():
        if tick.get_text().startswith('Soft'):
            tick.set_color('#a82428')
    fig.suptitle(rat.capitalize())
    save(fig,f'{stem}_{rat.upper()}')


def render(decoding,cons):
    consistency_matrices(cons['INTER'])
    plots={
        '2D':decoding.groupby(['rat','method','seed'],as_index=False)[MEASURES].mean(),
        'INTER':cons['INTER'].groupby(['rat','method','seed','peer_rat'],as_index=False).value.mean(),
        'INTRA':cons['INTRA'].groupby(['rat','method','seed','peer_seed'],as_index=False).value.mean(),
    }
    for key,frame in plots.items():
        export(frame,f'PLOT_POINTS_{key}.csv')
    for rat in reduced.RATS:
        test=plots['2D'][plots['2D'].rat.eq(rat)]
        points_panel([(test,'position_error_cm'),(test,'direction_bacc')],
                     ['Position error (cm)','Direction balanced accuracy'],rat,'FIGURE_2D')
        cross,run=(plots[key][plots[key].rat.eq(rat)].assign(value=lambda f:f.value*100) for key in ('INTER','INTRA'))
        points_panel([(cross,'value'),(run,'value')],['Inter-rat TRAIN R² (%)','Intra-rat TRAIN R² (%)'],rat,'EXTENDED_DATA_4')


def main():
    torch.set_num_threads(2)
    PLOTS.mkdir(exist_ok=True)
    if read(STATE)['status']!='complete':
        raise ValueError('The complete P1 panels require the Full campaign to finish')
    manifest=read(MANIFEST)
    cells=fit_sources(manifest,require_complete=True)
    atomic_json(OUT/'POSTPROCESS_STATUS.json',dict(stage='p1',status='running',updated=now()))
    with threadpool_limits(limits=2):
        decoding,pair_dec=final_decoding(cells)
        cons,pair_cons=consistency(cells)
        eff=efficiency(cells)
        render(decoding,cons)
    rows=[]
    for label,table,fields in [('decoding',pair_dec,MEASURES),('inter',pair_cons['INTER'],['value']),
                               ('intra',pair_cons['INTRA'],['value']),
                               ('efficiency',eff,['full_encoded_windows','reduced_encoded_windows',
                                                'full_peak_gpu_bytes','reduced_peak_gpu_bytes','full_seconds','reduced_seconds'])]:
        if label!='efficiency':
            fields=[f'{field}_{part}' for field in fields for part in ('full','reduced','reduced_minus_full')]
        for keys,group in table.groupby(['rat','mode','architecture']):
            rows.extend(dict(rat=keys[0],mode=keys[1],architecture=keys[2],section=label,metric=field,
                n=int(group[field].count()),median=group[field].median()) for field in fields if group[field].count())
    export(pd.DataFrame(rows),'SUMMARY.csv')
    atomic_json(OUT/'POSTPROCESS_STATUS.json',dict(stage='p1',status='complete',updated=now()))


if __name__=='__main__':
    main()
