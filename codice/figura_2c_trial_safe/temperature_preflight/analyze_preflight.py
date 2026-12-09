"""Read saved Achilles fits and evaluate a fixed TRAIN/VALID protocol."""
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .run_preflight import (OUT, ROOT, SEED, SPLITS, MODES, ARCHITECTURES, TEMPERATURES, STEPS,
                           directory, checkpoints, load_json, prepare_folds, relative, sha256, temporal)
from codice.figura_2c_trial_safe import run_achilles_time_soft_2d as original
from user_soft import temperature_grid_achilles_runner as behavior_grid
from user_soft.data import eligible_centers
from user_soft.loss import evaluate_soft
from user_soft.rat_runner import atomic_json

BEHAVIOR = ROOT/'results/parameter_optimization/temperature/achilles'
TEMPORAL = 'temporal_full_fold_matched'
BEHAVIOR_ARM = 'historical_behavior_fold0'
THREADS = 2
K_VALUES = (1, 3, 5, 9, 15, 25, 36, 50)
CACHE = OUT/'diagnostic_cells'
PLOT_DATA = OUT/'manifold_data'
ANCHOR_SEED = 9420
TOP_K = (5,10,50)


def finite_stats(values, prefix):
    return {f'{prefix}_{name}':float(value) for name,value in zip(
        ['p05','p25','median','p75','p95'],np.quantile(values,[.05,.25,.5,.75,.95]))}


def diagnostic_inputs(inputs, split, family):
    generator = torch.Generator().manual_seed(SEED+20000 if family==BEHAVIOR_ARM else ANCHOR_SEED)
    if family == BEHAVIOR_ARM:
        if split == 'valid':
            torch.randint(inputs['_train_size'], (512,), generator=generator)
        return torch.randint(len(inputs['time_id']), (512,), generator=generator), None
    sampler = temporal.TimeSoftSampler(inputs['time_id'],inputs['trial_id'],10,2.)
    return sampler.sample(512,generator)


def entropy(x):
    return -(x * x.clamp_min(torch.finfo(x.dtype).tiny).log()).sum(dim=1)


def affinity(q,p,offset):
    q_rank = rankdata(q, axis=1, method='average')
    p_rank = rankdata(p, axis=1, method='average')
    q_rank -= q_rank.mean(axis=1,keepdims=True)
    p_rank -= p_rank.mean(axis=1,keepdims=True)
    norm = np.linalg.norm(q_rank,axis=1)*np.linalg.norm(p_rank,axis=1)
    correlations = np.divide((q_rank*p_rank).sum(axis=1), norm, out=np.zeros_like(norm), where=norm>0)
    good = norm>0
    values = dict(spearman_defined_anchors=int(good.sum()),spearman_undefined_anchors=int((~good).sum()),
        spearman_mean=float(correlations[good].mean()) if good.any() else None,
        spearman_median=float(np.median(correlations[good])) if good.any() else None)
    for k in TOP_K:
        kk=min(k,p.shape[1])
        threshold=np.partition(p,p.shape[1]-kk,axis=1)[:,-kk,None]
        higher=p>threshold
        tied=p==threshold
        # The boundary tie block contributes its expected mass under uniform tie breaking.
        mass=(q*higher).sum(1)+(q*tied).sum(1)*(kk-higher.sum(1))/tied.sum(1)
        values[f'q_mass_top_{k}']=float(mass.mean())
    if offset is not None:
        assert np.all(offset.sum(1)==1)
        score=p[offset][:,None]
        ranks=1+(p>score).sum(1)+.5*((p==score).sum(1)-1)
        values.update(offset_rank_mean=float(ranks.mean()),offset_rank_median=float(np.median(ranks)),
                      offset_rank_p95=float(np.quantile(ranks,.95)),offset_p_mean=float(score.mean()))
    return values


def losses_and_affinity(z, inputs, metadata, specs, scales, info, split):
    indices, anchors=diagnostic_inputs(inputs,split,info['protocol'])
    batch={key:value[indices] for key,value in metadata.items()}
    kwargs=dict(temperature=info['embedding_temperature'],metadata_temperature=info['metadata_temperature'])
    if anchors is not None:
        kwargs.update(mode=info['target'],anchor_indices=anchors,time_offset=10,time_sigma=2.)
    with torch.inference_mode():
        result=evaluate_soft(z[indices],batch,specs,scales=scales,**kwargs)
        mask=result.candidate_mask & result.valid_rows[:,None]
        count=mask.sum(1)[result.valid_rows]
        assert count.min()==count.max()
        hp=entropy(result.P)[result.valid_rows].mean().item()
        hq=entropy(result.Q)[result.valid_rows].mean().item()
        ce=result.loss.item()
        uniform=math.log(int(count[0]))
        offset=None
        if anchors is not None:
            times,trials=batch['time_id'],batch['trial_id']
            offset=(((times[None,:]-times[anchors,None])==10)&(trials[None,:]==trials[anchors,None]))[mask].numpy().reshape(len(count),-1)
        q=result.Q[mask].numpy().reshape(len(count),-1)
        p=result.P[mask].numpy().reshape(len(count),-1)
        assert np.allclose(p.sum(1),1) and np.allclose(q.sum(1),1)
    keys=dict(info,split=split,n_anchors=len(count),candidate_count=int(count[0]))
    loss=dict(keys,cross_entropy=ce,h_q=hq,h_p=hp,kl_q_p=ce-hq,kl_q_uniform=uniform-hq,
              kl_p_uniform=uniform-hp,uniform_ce=uniform,measurement='recomputed_fixed_batch')
    relations=dict(keys,**affinity(q,p,offset))
    return loss,relations


def geometry(z, inputs, info, split):
    z=z.numpy().astype(np.float64)
    assert np.allclose(np.linalg.norm(z,axis=1),1,atol=2e-5)
    eigen=np.linalg.eigvalsh(np.cov(z,rowvar=False,ddof=0))[::-1].clip(min=0)
    spectrum=eigen/eigen.sum() if eigen.sum()>0 else np.zeros(3)
    nonzero=spectrum[spectrum>0]
    rng=np.random.default_rng(42)
    a=rng.integers(len(z),size=50000)
    b=rng.integers(len(z)-1,size=len(a))
    b += b>=a
    cosine=(z[a]*z[b]).sum(1).clip(-1,1)
    angles=np.degrees(np.arccos(cosine))
    ch,ce=np.histogram(cosine,bins=np.linspace(-1,1,41))
    ah,ae=np.histogram(angles,bins=np.linspace(0,180,37))
    longitude=(np.arctan2(z[:,1],z[:,0])+np.pi)/(2*np.pi)
    cells=np.clip((longitude*24).astype(int),0,23)+24*np.clip(((z[:,2]+1)*6).astype(int),0,11)
    return dict(info,split=split,n_windows=len(z),mean_vector_norm=float(np.linalg.norm(z.mean(0))),
        cov_eigenvalue_1=eigen[0],cov_eigenvalue_2=eigen[1],cov_eigenvalue_3=eigen[2],
        effective_rank=float(np.exp(-(nonzero*np.log(nonzero)).sum())) if len(nonzero) else None,
        cosine_mean=float(cosine.mean()),angle_mean_deg=float(angles.mean()),
        equal_area_occupancy=float(len(np.unique(cells))/288),antipodal_fraction_cos_below_minus_0p9=float((cosine<-.9).mean()),
        cosine_bin_edges=ce.tolist(),cosine_bin_counts=ch.tolist(),angle_bin_edges_deg=ae.tolist(),angle_bin_counts=ah.tolist(),
        **finite_stats(cosine,'cosine'),**finite_stats(angles,'angle_deg'))


def neighbors(train, query):
    out=[]
    k=max(K_VALUES)
    for start in range(0,len(query),256):
        sims=query[start:start+256]@train.T
        idx=np.argpartition(-sims,k-1,axis=1)[:,:k]
        values=np.take_along_axis(sims,idx,axis=1)
        out.append(np.take_along_axis(idx,np.lexsort((idx,-values),axis=1),axis=1))
    return np.concatenate(out)


def predictions(z, query, labels):
    idx=neighbors(z,query)
    position=np.cumsum(labels[idx,0],axis=1,dtype=np.float64)[:,np.array(K_VALUES)-1]/np.array(K_VALUES)
    direction=np.cumsum(labels[idx,1],axis=1)[:,np.array(K_VALUES)-1]>np.array(K_VALUES)/2
    return position,direction


def strict(inputs):
    return eligible_centers(SimpleNamespace(neural=inputs['windows'],trial_id=inputs['trial_id'].numpy(),
        time_id=inputs['time_id'].numpy(),session_id=np.zeros(len(inputs['time_id']),dtype=int)))


def decode(embeddings, data, info):
    train,valid=(strict(data[s]) for s in SPLITS)
    z,query=(embeddings[s].numpy()[rows] for s,rows in zip(SPLITS,(train,valid)))
    y,true=(data[s]['behavior'].numpy()[rows,:2] for s,rows in zip(SPLITS,(train,valid)))
    groups=data['train']['trial_id'].numpy()[train]
    inner_pos=np.empty((len(train),len(K_VALUES)))
    inner_dir=np.empty((len(train),len(K_VALUES)),dtype=bool)
    for fit,held in GroupKFold(3).split(z,groups=groups):
        inner_pos[held],inner_dir[held]=predictions(z[fit],z[held],y[fit])
    loss=np.median(np.abs(inner_pos-y[:,0,None]),axis=0)*100
    accuracy=np.array([balanced_accuracy_score(y[:,1],inner_dir[:,i]) for i in range(len(K_VALUES))])
    kp,kd=int(loss.argmin()),int(accuracy.argmax())
    pos,dr=predictions(z,query,y)
    return dict(info,split='valid',train_rows=len(train),valid_rows=len(valid),k_position=K_VALUES[kp],
        k_direction=K_VALUES[kd],median_position_abs_cm=float(np.median(np.abs(pos[:,kp]-true[:,0]))*100),
        direction_balanced_accuracy=float(balanced_accuracy_score(true[:,1],dr[:,kd])),
        inner_train_position_error_cm=float(loss[kp]),inner_train_direction_balanced_accuracy=float(accuracy[kd]),
        decoder='cosine_knn_groupcv_train_trials_separate_k')


def encode(model, inputs):
    model.eval()
    with torch.inference_mode():
        return torch.nn.functional.normalize(torch.cat([temporal.soft_trial_safe._encode(model, batch)
            for batch in inputs['windows'].split(512)]),dim=1)


def calculate(embeddings,data,meta,scales,specs,info,do_decode=True):
    result={key:[] for key in ('loss','geometry','affinity','decoding')}
    for split in SPLITS:
        z=embeddings[split]
        loss,relations=losses_and_affinity(z,data[split],meta[split],specs,scales,info,split)
        result['loss'].append(loss)
        result['affinity'].append(relations)
        result['geometry'].append(geometry(z,data[split],info,split))
    if do_decode:
        result['decoding'].append(decode(embeddings,data,info))
    return result


def behavior_cells():
    datasets=behavior_grid.read_subject('achilles',SPLITS)
    data={s:{k:torch.as_tensor(d[k]) for k in ('trial_id','time_id','source_id')} |
          dict(windows=d['prepared']['windows'],_train_size=len(datasets['train']['source_id']),
          behavior=torch.as_tensor(np.column_stack([d['position'][:,0],d['direction']])))
          for s,d in datasets.items()}
    files=sorted(BEHAVIOR.glob('*/*/observed/*/seed_42/FIT_MANIFEST.json'))
    assert len(files)==54
    for manifest in files:
        folder=manifest.parent
        name='behavior_'+'_'.join(folder.relative_to(BEHAVIOR).parts)
        destination=CACHE/f'{name}.json'
        if destination.exists():
            continue
        try:
            record=load_json(manifest)
            archived_path_escape_repaired=False
        except json.JSONDecodeError:
            raw=manifest.read_text(encoding='utf-8-sig')
            record=json.loads(raw.replace(r'\storico_2026-10-28',r'\\storico_2026-10-28'))
            archived_path_escape_repaired=True
        config=record['config']
        assert not config['shuffle'] and config['fold']==0 and config['subject']=='achilles' and record['updates']==10000
        checkpoint=Path(record['checkpoint_path'])
        assert sha256(checkpoint)==record['checkpoint_sha256']
        embeddings={}
        evidence={'fit_manifest':relative(manifest),'checkpoint':relative(checkpoint),'checkpoint_sha256':record['checkpoint_sha256'],
                  'archived_path_escape_repaired_in_memory':archived_path_escape_repaired}
        for split in SPLITS:
            path=folder/f'{split}_embedding.npz'
            with np.load(path,allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['source_id'],datasets[split]['source_id'])
                np.testing.assert_array_equal(archive['position'],datasets[split]['position'])
                np.testing.assert_array_equal(archive['direction'],datasets[split]['direction'])
                embeddings[split]=torch.from_numpy(archive['embedding_unit'])
            evidence[f'{split}_embedding_sha256']=sha256(path)
        info=dict(rat='achilles',protocol=BEHAVIOR_ARM,target=config['target'],architecture=config['architecture'],seed=SEED,fold=0,
            embedding_temperature=config['embedding_temperature'],metadata_temperature=config['metadata_temperature'],
            update=10000,source=relative(manifest),initialization='archived_training')
        metadata={s:behavior_grid.metadata_for(d,config) for s,d in datasets.items()}
        result=calculate(embeddings,data,metadata,record['scales'],config['metadata_specs'],info)
        archived=load_json(folder/'FIXED_BATCH_LOSS_DIAGNOSTICS.json')
        for s in SPLITS:
            native=next(r for r in archived if r['split']==s)
            computed=next(r for r in result['loss'] if r['split']==s)
            disagreement=max(abs(computed[a]-native[b]) for a,b in [('cross_entropy','loss'),('h_q','Q_entropy_mean'),('h_p','P_entropy_mean')])
            computed['archive_max_abs_difference']=disagreement
        if (folder/'TRAIN_VALID_DIAGNOSTICS.json').exists():
            path=folder/'TRAIN_VALID_DIAGNOSTICS.json'
            evidence['historical_curve']=relative(path)
            for entry in load_json(path):
                if entry['update'] not in STEPS[:-1]: continue
                for s in SPLITS:
                    old=entry[s]
                    hq,hp,ce=old['Q_entropy_mean'],old['P_entropy_mean'],old['loss']
                    k=old['candidate_count_max']
                    assert k==old['candidate_count_min']
                    u=math.log(k)
                    result['loss'].append(dict(info,update=entry['update'],split=s,source=relative(path),n_anchors=old['valid_rows'],
                        candidate_count=k,cross_entropy=ce,h_q=hq,h_p=hp,kl_q_p=ce-hq,kl_q_uniform=u-hq,kl_p_uniform=u-hp,
                        uniform_ce=u,measurement='archived_fixed_batch'))
        np.savez_compressed(PLOT_DATA/f'{name}.npz',embedding=embeddings['valid'].numpy(),behavior=data['valid']['behavior'].numpy())
        result['evidence']=dict(info,**evidence)
        atomic_json(destination,result)
    print(f'Behavior observed: {len(files)} final cells evaluated',flush=True)


def temporal_cells():
    folds=prepare_folds()
    for fold,mode,arch,tau in itertools.product(original.FOLDS,MODES,ARCHITECTURES,TEMPERATURES):
        folder=directory(mode,arch,fold,tau)
        done=folder/('decoding.json' if tau==1. else 'FIT.json')
        if not done.exists(): continue
        record=load_json(done)
        config=record['config']
        steps=checkpoints(folder)
        if tau!=1.: steps={0:folder/'initial_state.pt',**steps}
        data=folds[fold]
        meta={s:{k:d[k] for k in ('trial_id','time_id','behavior')} for s,d in data.items()}
        for step,path in steps.items():
            name=f'temporal_fold{fold}_{mode}_{arch}_tau{tau:g}_step{step}'
            destination=CACHE/f'{name}.json'
            if destination.exists(): continue
            saved=torch.load(path,map_location='cpu',weights_only=True)
            assert saved['step']==step
            if step:
                assert saved['config']==config
                expected=(record['artifacts'][path.relative_to(folder).as_posix()] if tau==1.
                          else record['checkpoint_sha256'][str(step)])
                assert sha256(path)==expected
            model=temporal.soft_trial_safe.make_model(arch,config['n_features'],3,'cpu')
            model.load_state_dict(saved['model'])
            embeddings={s:encode(model,d) for s,d in data.items()}
            numerical_check={}
            if step and tau!=1.:
                ref_checkpoint=checkpoints(directory(mode,arch,fold,1.))[step]
                ref=torch.load(ref_checkpoint,map_location='cpu',weights_only=True)
                assert torch.equal(saved['batch_generator_rng'],ref['batch_generator_rng'])
                numerical_check['historical_batch_rng_exact_match']=True
            if step==10000 and tau==1.:
                for s,z in embeddings.items():
                    with np.load(folder/f'{s}_embedding.npz',allow_pickle=False) as reference:
                        archived=reference['embedding_unit']
                        regenerated=z.numpy()
                        dots=(archived.astype(np.float64)*regenerated).sum(axis=1)
                        numerical_check[f'{s}_archive_cpu_coordinate_max_abs']=float(np.max(np.abs(archived-regenerated)))
                        numerical_check[f'{s}_archive_cpu_cosine_min']=float(dots.min())
                        assert np.quantile(dots,.01)>.995, f'Embedding mismatch {name} {s}'
            info=dict(rat='achilles',protocol=TEMPORAL,target=mode,architecture=arch,seed=SEED,fold=fold,
                embedding_temperature=tau,metadata_temperature=.5,update=step,source=relative(path),
                initialization='stored_pre_update' if step==0 else 'archived_training')
            result=calculate(embeddings,data,meta,config.get('behavior_scales'),config.get('behavior_specs',()),info)
            if step==10000:
                np.savez_compressed(PLOT_DATA/f'{name}.npz',embedding=embeddings['valid'].numpy(),behavior=data['valid']['behavior'].numpy())
            result['evidence']=dict(info,checkpoint_sha256=sha256(path),**numerical_check)
            atomic_json(destination,result)
        print(f'Diagnosed fold={fold} {mode} {arch} tau={tau:g}',flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('scope',choices=['behavior','temporal'])
    args=parser.parse_args()
    torch.set_num_threads(THREADS)
    CACHE.mkdir(exist_ok=True)
    PLOT_DATA.mkdir(exist_ok=True)
    with threadpool_limits(limits=THREADS):
        if args.scope=='behavior':
            behavior_cells()
        else:
            temporal_cells()


if __name__=='__main__':
    main()
