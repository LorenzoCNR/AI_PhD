"""Per-time TRAIN-only kNN direction probes for frozen 3H and Time models."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

from cebra_replica.monkey.monkey_matched import matched
from user_soft.data import assert_disjoint, sha256
from user_soft.monkey_data import load_train_validation, load_test_for_export
from codice.figura_2c_trial_safe import run_monkey_time_sampling_pilot as soft
from codice.figura_2c_trial_safe import run_monkey_heldout_cebra as ceb
from codice.figura_2c_trial_safe import soft_trial_safe
from codice.figura_2c_trial_safe.score_monkey_time_sampling_pilot import embed

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figura_3/campagna_finale'
TIME=ROOT/'results/figura_3/b/stime/soft_time'
SEEDS=(42,43,44,45,46)


def decode_by_time(train_z,test_z,train,test,method,seed):
    a=np.lexsort((train.time_id[train.valid_mask],train.trial_id[train.valid_mask]))
    b=np.lexsort((test.time_id[test.valid_mask],test.trial_id[test.valid_mask]))
    train_z=train_z[a];test_z=test_z[b]
    train_times=train.time_id[train.valid_mask][a].reshape(-1,591)
    test_times=test.time_id[test.valid_mask][b].reshape(-1,591)
    np.testing.assert_array_equal(train_times,np.tile(np.arange(5,596),(len(train_times),1)))
    np.testing.assert_array_equal(test_times,np.tile(np.arange(5,596),(len(test_times),1)))
    train_y=train.direction[train.valid_mask][a].reshape(-1,591)
    test_y=test.direction[test.valid_mask][b].reshape(-1,591)
    assert np.all(train_y==train_y[:,[0]]) and np.all(test_y==test_y[:,[0]])
    train_z=train_z.reshape(len(train_y),591,4)
    test_z=test_z.reshape(len(test_y),591,4)
    train_z=train_z/np.linalg.norm(train_z,axis=2,keepdims=True)
    test_z=test_z/np.linalg.norm(test_z,axis=2,keepdims=True)
    similarity=np.einsum('atd,btd->tab',test_z,train_z,optimize=True)
    neighbors=np.argpartition(similarity,-36,axis=2)[:,:,-36:]
    votes=np.eye(8,dtype=np.int8)[train_y[:,0][neighbors]].sum(axis=2)
    pred=votes.argmax(axis=2)
    correct=pred==test_y[:,0][None,:]
    present=np.unique(test_y[:,0])
    balanced=np.stack([correct[:,test_y[:,0]==label].mean(axis=1) for label in present]).mean(axis=0)
    return pd.DataFrame(dict(method=method,seed=seed,time_bin=np.arange(5,596),
        time_from_onset_ms=np.arange(5,596)-100,accuracy=correct.mean(axis=1),
        balanced_accuracy=balanced,train_trials=len(train_y),test_trials=len(test_y),
        n_classes_test=len(present),k=36))


def source_folder(seed,case,lag=100):
    if seed==46:
        return OUT/f'seed_46/lag_{lag}/{case}'
    if case=='full':
        if lag!=100:
            raise ValueError('Full Time is archived only for +100 ms')
        return TIME/f'heldout_full_time_100ms_multiseed/seed_{seed}/full'
    if seed==42:
        if lag==10:
            return TIME/('heldout_sampling_cebra_comparison_seed_42' if case=='cebra_time'
                         else 'heldout_sampling_pilot_seed_42')/case
        return TIME/f'heldout_sampling_time_lag_100ms_seed_42/{case}'
    return TIME/f'heldout_sampling_time_lag_multiseed/seed_{seed}/lag_{lag}/{case}'


def load_time_embeddings(seed,case,lag,rows,prep):
    folder=source_folder(seed,case,lag)
    m=json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
    checkpoint=folder/('encoder.pt' if case=='cebra_time' else 'step_10000.pt')
    if sha256(checkpoint)!=m['artifacts'][checkpoint.name]:
        raise ValueError(f'Checkpoint changed: {checkpoint}')
    if case=='cebra_time':
        assert m['config']['seed']==seed and m['config']['time_offsets']==lag
        model=ceb.new_encoder().eval()
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    else:
        assert m['seed']==seed and m['time_offset']==lag and m['steps']==10000
        model=soft_trial_safe.make_model('transformer',65,4,soft.DEVICE).eval()
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
    model.load_state_dict(state)
    cache=OUT/'embedding_cache'/f'{case}_{lag}_seed_{seed}.npz'
    cache.parent.mkdir(parents=True,exist_ok=True)
    checkpoint_hash=sha256(checkpoint)
    splits=('train','valid','test')
    arrays=None
    if cache.exists():
        with np.load(cache,allow_pickle=False) as data:
            if str(data['checkpoint_sha256'])==checkpoint_hash and all(f'{s}_z' in data for s in splits):
                for split in splits:
                    np.testing.assert_array_equal(data[f'{split}_ids'],rows[split].source_id[rows[split].valid_mask])
                arrays={split:data[f'{split}_z'].copy() for split in splits}
    if arrays is None:
        arrays={s:embed(model,rows[s],prep[s],rows[s].valid_mask) for s in splits}
        np.savez_compressed(cache,**{f'{s}_z':arrays[s] for s in splits},
            **{f'{s}_ids':rows[s].source_id[rows[s].valid_mask] for s in splits},
            checkpoint_sha256=checkpoint_hash)
    return arrays,dict(checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=checkpoint_hash,
                       cache=str(cache.relative_to(ROOT)),cache_sha256=sha256(cache))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Frozen encoder export requires the existing CUDA environment')
    OUT.mkdir(parents=True,exist_ok=True)
    rows=load_train_validation(ROOT,'active')
    rows['test']=load_test_for_export(ROOT,'active')
    assert_disjoint(rows)
    train,test=rows['train'],rows['test']
    prep={split:soft.prepared(rows[split]) for split in ('train','valid','test')}
    records=[]; parents=[]
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            train3h,train_src,_=matched('direction',4,seed,'train')
            test3h,test_src,_=matched('direction',4,seed,'test')
            for model in ('CEBRA','Soft CNN','Soft Transformer'):
                arrays=[]
                for split,source in (('train',train3h),('test',test3h)):
                    reference=rows[split]
                    expected=reference.trial_id[reference.valid_mask].astype(np.int64)*600+reference.time_id[reference.valid_mask]
                    a=source[model]
                    actual=a['trial_id'].astype(np.int64)*600+a['time_id']
                    order=np.argsort(actual)
                    idx=order[np.searchsorted(actual[order],expected)]
                    np.testing.assert_array_equal(actual[idx],expected)
                    np.testing.assert_array_equal(a['direction'][idx],reference.direction[reference.valid_mask])
                    arrays.append(a['embedding_raw'][idx])
                records.append(decode_by_time(*arrays,train,test,model+' Direction',seed))
            for case,label in (('cebra_time','CEBRA Time 100 ms'),
                               ('sampled','Soft Transformer Time 100 ms Reduced'),
                               ('full','Soft Transformer Time 100 ms')):
                arrays,source=load_time_embeddings(seed,case,100,rows,prep)
                records.append(decode_by_time(arrays['train'],arrays['test'],train,test,label,seed))
                parents.append(dict(method=label,seed=seed,**source))
            print('Direction timecourse seed',seed,'complete',flush=True)
    result=pd.concat(records,ignore_index=True)
    assert len(result)==len(SEEDS)*6*591
    result.to_csv(OUT/'DIRECTION_OVER_TIME_SEEDS.csv',index=False)
    summaries=result.groupby(['method','time_bin','time_from_onset_ms'],as_index=False).agg(
        median_accuracy=('accuracy','median'),q25_accuracy=('accuracy',lambda x:x.quantile(.25)),
        q75_accuracy=('accuracy',lambda x:x.quantile(.75)),mean_balanced_accuracy=('balanced_accuracy','mean'),
        n=('seed','size'),train_trials=('train_trials','first'),test_trials=('test_trials','first'))
    summaries.to_csv(OUT/'DIRECTION_OVER_TIME_SUMMARY.csv',index=False)
    colors={'CEBRA Direction':'#735da3','Soft CNN Direction':'#3368a5','Soft Transformer Direction':'#bf4234',
            'CEBRA Time 100 ms':'#735da3','Soft Transformer Time 100 ms':'#bf4234',
            'Soft Transformer Time 100 ms Reduced':'#d28427'}
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,layout='constrained')
    for ax,condition in zip(axes,('Direction','Time 100 ms')):
        for method,g in summaries.groupby('method'):
            if ('Time' in method)!=(condition=='Time 100 ms'):
                continue
            x=g.time_from_onset_ms.to_numpy()
            ax.plot(x,g.median_accuracy.to_numpy()*100,color=colors[method],lw=1.5,label=method)
        ax.axhline(12.5,color='grey',linestyle=':',lw=1)
        ax.axvline(0,color='grey',linestyle='--',lw=1)
        ax.set(title=condition,xlabel='Time from movement onset (ms)',ylim=(0,100))
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=7)
    axes[0].set_ylabel('Direction accuracy (%)')
    for suffix in ('png','pdf'):
        fig.savefig(OUT/f'DIRECTION_OVER_TIME.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    (OUT/'DIRECTION_OVER_TIME_PROVENANCE.json').write_text(json.dumps(dict(
        source='frozen 3H Direction and Time +100 ms checkpoints',
        train_trials=141,test_trials=26,time_bins=[5,595],onset_bin=100,seeds=list(SEEDS),
        decoder='cosine kNN36 independently per time bin, fitted on TRAIN',
        smoothing='input Gaussian SD 40 ms, centered, noncausal; no additional curve smoothing',
        receptive_field='10 bins, [-5,+4] relative to labelled bin',
        chance='12.5% for balanced eight-class chance; dataset class frequencies vary',
        interpretation='not a causal prediction due to bidirectional smoothing and context',
        sources=parents),indent=2),encoding='utf-8')
    print('Direction timecourse complete',len(result),flush=True)


if __name__=='__main__':
    main()
