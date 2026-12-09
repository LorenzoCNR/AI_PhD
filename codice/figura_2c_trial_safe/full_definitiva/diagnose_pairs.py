"""Run common exact diagnostics on saved Full and Reduced checkpoints."""
import argparse
import hashlib
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .analyze_pairs import KEYS, KS, PLOTS, fit_sources, pair, save, export, sources_for_split
from .run_full_definitiva import (
    ROOT, OUT, MANIFEST, STATE, MODELS,
    DEVICE, original, reduced, temporal, read, local, sha256, steps_at,
)
from user_soft.loss import fit_distance_scales
from user_soft.rat_runner import atomic_json, now

from ..temperature_preflight.analyze_preflight import (TEMPORAL, BEHAVIOR_ARM, diagnostic_inputs, losses_and_affinity, geometry)

CACHE=OUT/'diagnostic_cells'
SPLITS=('train','valid')
MILESTONES=(0,500,1000,2000,5000,10000)


@torch.inference_mode()
def encode(checkpoint,arch,data):
    saved=temporal.soft_trial_safe._read_checkpoint(checkpoint)
    model=temporal.soft_trial_safe.make_model(arch,data['train']['windows'].shape[-1],3,DEVICE)
    model.load_state_dict(saved['model'])
    model.eval()
    return {s:torch.cat([torch.nn.functional.normalize(temporal.soft_trial_safe._encode(
        model,b.to(DEVICE)),dim=1).cpu() for b in data[s]['windows'].split(512)]) for s in SPLITS}


@torch.inference_mode()
def valid_decode(embeddings,data):
    train,valid=(embeddings[s].to(DEVICE) for s in SPLITS)
    y,true=(data[s]['behavior'].numpy() for s in SPLITS)
    direction=y[:,1:].argmax(1)
    true_direction=true[:,1:].argmax(1)
    neighbors=np.concatenate([(chunk@train.T).topk(max(KS),dim=1).indices.cpu().numpy() for chunk in valid.split(256)])
    position,directions={},{}
    for k in KS:
        ix=neighbors[:,:k]
        pred=y[ix,0].mean(1)
        position[k]=float(np.median(np.abs(true[:,0]-pred))*100)
        vote=direction[ix].sum(1)>k/2
        directions[k]=float(balanced_accuracy_score(true_direction,vote))
    kp=min(KS,key=position.get)
    kd=max(KS,key=directions.get)
    return dict(valid_position_error_cm=position[kp],valid_direction_bacc=directions[kd],k_position=kp,k_direction=kd,
        decoder_scope='VALID selection scores, full official split support')


def support_hash(inputs,split,family):
    ids,anchors=diagnostic_inputs(inputs,split,family)
    h=hashlib.sha256(inputs['source_id'][ids].numpy().astype('<i8').tobytes())
    if anchors is not None:
        h.update(anchors.numpy().astype('<i8').tobytes())
    return h.hexdigest()


def diagnose(key,arm,entry,data,terminal_only=False):
    rat,seed,fold,mode,arch=key
    folder=ROOT/entry['folder']
    behavior=mode=='direction_position'
    family=BEHAVIOR_ARM if behavior else TEMPORAL
    if behavior:
        metadata={s:{'behavior':data[s]['behavior']} for s in SPLITS}
        specs=temporal.BEHAVIOR_SPECS
        scales=fit_distance_scales(metadata['train'],specs,split='train',source_ids=data['train']['source_id'])
    else:
        metadata={s:{name:data[s][name] for name in ('time_id','trial_id','behavior')} for s in SPLITS}
        specs=temporal.BEHAVIOR_SPECS if mode=='time_behavior_soft' else ()
        scales=fit_distance_scales(metadata['train'],specs,split='train',source_ids=data['train']['source_id']) if specs else None
    hashes={s:support_hash(data[s],s,family) for s in SPLITS}
    if behavior:
        checkpoints={10000:ROOT/entry['checkpoint']}
    elif arm=='Reduced':
        checkpoints={10000:folder/'checkpoint.pt'}
    else:
        checkpoints=steps_at(folder)
    for step in (10000,) if terminal_only else MILESTONES:
        if step not in checkpoints:
            continue
        path=checkpoints[step]
        dest=CACHE/f'{rat}_{seed}_{fold}_{mode}_{arch}_{arm}_{step:05d}.json'
        if dest.exists():
            continue
        if step==10000:
            embeddings={s:torch.from_numpy(sources_for_split(entry,s,data[s])[0]) for s in SPLITS}
        else:
            embeddings=encode(path,arch,data)
        info=dict(zip(KEYS,key),arm=arm,protocol=family,target=mode,update=step,embedding_temperature=1.,
            metadata_temperature=.5,checkpoint=local(path),checkpoint_sha256=sha256(path))
        loss=[]
        geom=[]
        aff=[]
        for s in SPLITS:
            l,a=losses_and_affinity(embeddings[s],data[s],metadata[s],specs,scales,info,s)
            loss.append(dict(l,ce_minus_log_candidate_count=l['cross_entropy']-l['uniform_ce'],support_sha256=hashes[s]))
            aff.append(dict(a,support_sha256=hashes[s]))
            geom.append(geometry(embeddings[s],data[s],info,s))
        decoded=dict(info,split='valid',**valid_decode(embeddings,data))
        atomic_json(dest,dict(loss=loss,geometry=geom,affinity=aff,decoding=[decoded]))


def paired_diagnostics(frames):
    loss=frames['loss']
    fields=['cross_entropy','h_q','h_p','kl_q_p','kl_q_uniform','kl_p_uniform','uniform_ce','candidate_count']
    loss_pairs=pair(loss,KEYS+['update','split','support_sha256'],fields)
    assert np.allclose(loss_pairs['h_q_full'],loss_pairs['h_q_reduced'],atol=1e-5)
    assert loss_pairs.candidate_count_full.eq(loss_pairs.candidate_count_reduced).all()
    export(loss_pairs,'EXACT_LOSS_PAIRED.csv')
    fields=['mean_vector_norm','effective_rank','equal_area_occupancy','angle_deg_median',
            'antipodal_fraction_cos_below_minus_0p9','cov_eigenvalue_1','cov_eigenvalue_2','cov_eigenvalue_3']
    geo_pairs=pair(frames['geometry'],KEYS+['update','split'],fields)
    export(geo_pairs,'GEOMETRY_PAIRED.csv')
    affinity=pair(frames['affinity'],KEYS+['update','split','support_sha256'],
        ['spearman_mean','q_mass_top_5','q_mass_top_10','q_mass_top_50','offset_rank_median'])
    export(affinity,'AFFINITY_PAIRED.csv')
    aggregate=[]
    for section,frame in [('exact_loss',loss_pairs),('geometry',geo_pairs),('affinity',affinity)]:
        fields=[c for c in frame if c.endswith('_reduced_minus_full')]
        grouped=frame.groupby(['rat','mode','architecture','split','update'])[fields].agg(['count','median'])
        grouped.columns=['_'.join(c) for c in grouped.columns]
        export(grouped.reset_index(),f'{section.upper()}_PAIRED_SUMMARY.csv')
        final_valid=frame[(frame['update']==10000)&frame.split.eq('valid')]
        for (rat,mode,arch),group in final_valid.groupby(['rat','mode','architecture']):
            aggregate.extend(dict(rat=rat,mode=mode,architecture=arch,section=section,metric=field,
                n=int(group[field].count()),median=group[field].median()) for field in fields if group[field].count())
    summary=pd.read_csv(OUT/'SUMMARY.csv')
    summary=summary[~summary.section.isin(['exact_loss','geometry','affinity'])]
    export(pd.concat([summary,pd.DataFrame(aggregate)],ignore_index=True),'SUMMARY.csv')


def diagnostic_plots(frames):
    loss=frames['loss']
    for rat in reduced.RATS:
        fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
        for ax,(metric,split) in zip(axes.flat,itertools.product(('cross_entropy','kl_q_p'),SPLITS)):
            f=loss[(loss.rat==rat)&(loss.split==split)&(loss['mode']!='direction_position')]
            for (mode,arch,arm),group in f.groupby(['mode','architecture','arm']):
                series=group.groupby('update')[metric].median()
                label=f'{"Time" if mode=="time_soft" else "Hybrid"} {arch} {arm}'
                ax.plot(series.index,series,marker='o',ms=3,label=label)
            ax.set(title=split.upper(),xlabel='Updates',ylabel='CE' if metric=='cross_entropy' else 'KL(Q || P)')
            ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7,ncol=2)
        save(fig,f'EXACT_LOSS_{rat.upper()}')
        geo=frames['geometry']
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
        g=geo[(geo.rat==rat)&(geo.split=='valid')&(geo['update']==10000)&(geo['mode']!='direction_position')]
        for ax,(metric,label) in zip(axes,[('mean_vector_norm','Mean vector norm'),
                                          ('effective_rank','Effective rank'),('equal_area_occupancy','Sphere occupancy')]):
            tags=[]
            points=[]
            for (mode,arch,arm),rows in g.groupby(['mode','architecture','arm']):
                tags.append(f'{"Time" if mode=="time_soft" else "Hybrid"} {arch}\n{arm}')
                points.append(rows[metric].to_numpy())
            ax.boxplot(points,vert=False,tick_labels=tags,showfliers=False)
            ax.set_xlabel(label)
            ax.grid(axis='x',alpha=.2)
        save(fig,f'GEOMETRY_{rat.upper()}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-existing',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    CACHE.mkdir(exist_ok=True)
    if not args.check_existing and read(STATE)['status']!='complete':
        raise ValueError('Run the bulk diagnostics after Full training completes')
    manifest=read(MANIFEST)
    sources=fit_sources(manifest,require_complete=not args.check_existing)
    with threadpool_limits(limits=2):
        for rat in (('achilles',) if args.check_existing else reduced.RATS):
            folds,_=original.prepare_folds(rat)
            for fold,data in folds.items():
                if args.check_existing and fold:
                    continue
                data.update({s:dict(data[s],_train_size=len(data['train']['source_id'])) for s in SPLITS})
                for key,arms in sources.items():
                    if (key[0],key[2])!=(rat,fold) or (args.check_existing and (key[1]!=42 or key[4]!='cnn')):
                        continue
                    for arm,entry in arms.items():
                        if entry:
                            diagnose(key,arm,entry,data,terminal_only=args.check_existing)
            print(f'Exact diagnostics completed: {rat}',flush=True)
    records=[read(path) for path in CACHE.glob('*.json')]
    frames={key:pd.DataFrame([row for r in records for row in r[key]])
            for key in ('loss','geometry','affinity','decoding')}
    if args.check_existing:
        report={}
        for name,frame in frames.items():
            export(frame,f'PREFLIGHT_DIAGNOSTICS_{name.upper()}.csv')
            report[name]=len(frame)
        print(f'Existing checkpoint diagnostics verified: {report}',flush=True)
        return
    for name,file in [('loss','EXACT_LOSS_ALL.csv'),('geometry','GEOMETRY_DIAGNOSTICS.csv'),
                      ('affinity','AFFINITY_DIAGNOSTICS.csv'),('decoding','DECODING_BY_CHECKPOINT.csv')]:
        assert not frames[name].duplicated(KEYS+['arm','split','update']).any()
        export(frames[name],file)
    paired_diagnostics(frames)
    diagnostic_plots(frames)
    atomic_json(OUT/'DIAGNOSTICS_STATUS.json',dict(status='complete',rows={k:len(v) for k,v in frames.items()},updated=now()))


if __name__=='__main__':
    main()
