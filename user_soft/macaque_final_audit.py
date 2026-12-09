"""Inventory verified macacque datasets, existing results and run histories."""
from pathlib import Path
import csv
import json
import hashlib
import shutil
import itertools
import numpy as np
import pandas as pd

from user_soft.monkey_data import load_train_validation, load_test_for_export
from user_soft.data import assert_disjoint, sha256

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figura_3/campagna_finale'
SRC=ROOT/'results/figura_3/verifica_e_tracce'
TIME=ROOT/'results/figura_3/b/stime/soft_time'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=[]
    sources=[]
    for pop in ('active','passive','all'):
        splits=load_train_validation(ROOT,pop)
        splits['test']=load_test_for_export(ROOT,pop)
        assert_disjoint(splits)
        for split,rows in splits.items():
            valid=rows.valid_mask
            counts=np.bincount(rows.direction[valid],minlength=8)
            summary.append(dict(population=pop,split=split,trials=len(np.unique(rows.trial_id)),
                active_trials=len(np.unique(rows.trial_id[rows.passive==0])),
                passive_trials=len(np.unique(rows.trial_id[rows.passive==1])),
                rows=len(rows.neural),strict_windows=int(valid.sum()),neurons=rows.neural.shape[1],
                bin_ms=1,trial_length_ms=600,gaussian_smoothing_sd_ms=40,
                direction_counts_json=json.dumps(counts.tolist()),
                source_sha256=rows.provenance['source_sha256'],
                strict_source_sha256=hashlib.sha256(rows.source_id[valid].tobytes()).hexdigest()))
            sources.append(rows.provenance)
    pd.DataFrame(summary).to_csv(OUT/'DATASET_SPLITS.csv',index=False)
    (OUT/'DATASET_PROVENANCE.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
    for f in ('FIGURE_3H_MANIFEST.json','EXT8F_MATCHED_MANIFEST.json'):
        record=json.loads((SRC/f).read_text(encoding='utf-8-sig'))
        if record['status']!='complete':
            raise ValueError(f'Incomplete {f}')
        for cell in record['grid']:
            for split in ('train','test'):
                data=cell[split]
                if data['n_trials']<=0 or data['n_rows']<=0:
                    raise ValueError(f'Invalid support {f}')
    direction_source=ROOT/'results/figura_3/ext8/storico_2026-10-29/d/ED8_D_Soft_Direction_Decoding_Over_Time.csv'
    shutil.copy2(direction_source,OUT/'ED8_DIRECTION_BEHAVIOR_TIMECOURSE.csv')
    old=pd.read_csv(TIME/'heldout_sampling_time_lag_multiseed/per_seed.csv')
    old['arm']='reduced'
    full=pd.read_csv(TIME/'heldout_full_time_100ms_multiseed/per_seed.csv')
    full=full[full.case.eq('full_10000')].copy()
    full['model']='soft_sampled_time'; full['lag_ms']=100; full['arm']='full'
    full=full.rename(columns={'seconds':'training_seconds'})
    joined=pd.concat([old,full],ignore_index=True,sort=False)
    new=OUT/'seed_46/seed46_scores.csv'
    if new.is_file():
        extra=pd.read_csv(new)
        extra['arm']=extra.model.map({'full':'full','sampled':'reduced','cebra_time':'reduced'})
        extra['model']=extra.model.replace({'full':'soft_sampled_time','sampled':'soft_sampled_time'})
        for idx,row in extra.iterrows():
            lag=int(row.lag_ms)
            case='cebra_time' if row.model=='cebra_time' else ('full' if row.arm=='full' else 'sampled')
            manifest=json.loads((OUT/f'seed_46/lag_{lag}/{case}/manifest.json').read_text(encoding='utf-8'))
            extra.loc[idx,'training_seconds']=manifest['active_seconds']
        joined=pd.concat([joined,extra],ignore_index=True,sort=False)
    joined['method']=joined.apply(lambda r: 'CEBRA Time' if r['model']=='cebra_time'
        else ('Soft Transformer Time Full' if r['arm']=='full' else 'Soft Transformer Time Reduced'),axis=1)
    joined.to_csv(OUT/'TIME_LAG_SEED_SCORES.csv',index=False)
    features=['knn36_position_xy_r2','knn36_median_euclidean_position_error_cm',
              'knn36_direction_balanced_accuracy','ridge_position_xy_r2','training_seconds']
    summaries=[]
    for (method,lag),group in joined.groupby(['method','lag_ms']):
        row=dict(method=method,lag_ms=lag,n_seeds=len(group),seeds=','.join(map(str,sorted(group.seed.astype(int)))))
        for metric in features:
            values=group[metric].dropna().to_numpy(float)
            row.update({metric+'_median':float(np.median(values)),metric+'_q25':float(np.quantile(values,.25)),
                        metric+'_q75':float(np.quantile(values,.75)),metric+'_mean':float(np.mean(values)),
                        metric+'_sd':float(np.std(values,ddof=1)) if len(values)>1 else None})
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(OUT/'TIME_LAG_SUMMARY.csv',index=False)
    pairs=[]
    for method in ('CEBRA Time','Soft Transformer Time Reduced'):
        data=joined[joined.method.eq(method)]
        for seed in sorted(data.seed.unique()):
            a=data[(data.seed==seed)&(data.lag_ms==10)]
            b=data[(data.seed==seed)&(data.lag_ms==100)]
            if len(a)==len(b)==1:
                row=dict(comparison='100 ms minus 10 ms',method=method,seed=int(seed))
                for metric in features:
                    row[metric+'_difference']=float(b.iloc[0][metric]-a.iloc[0][metric])
                pairs.append(row)
    soft=joined[joined.method.str.startswith('Soft Transformer')]
    for seed in sorted(soft.seed.unique()):
        a=soft[(soft.seed==seed)&soft.method.str.endswith('Full')]
        b=soft[(soft.seed==seed)&soft.method.str.endswith('Reduced')&(soft.lag_ms==100)]
        if len(a)==len(b)==1:
            row=dict(comparison='Reduced minus Full at 100 ms',method='Soft Transformer Time',seed=int(seed))
            for metric in features:
                row[metric+'_difference']=float(b.iloc[0][metric]-a.iloc[0][metric])
            pairs.append(row)
    pd.DataFrame(pairs).to_csv(OUT/'TIME_PAIRED_DIFFERENCES.csv',index=False)
    histories=[]
    for seed,lag,case in itertools.product((42,43,44,45,46),(10,100),('cebra_time','sampled','full')):
        if case=='full' and lag!=100:
            continue
        if seed==46:
            folder=OUT/f'seed_46/lag_{lag}/{case}'
        elif case=='full':
            folder=TIME/f'heldout_full_time_100ms_multiseed/seed_{seed}/full'
        elif seed==42:
            folder=TIME/('heldout_sampling_cebra_comparison_seed_42' if lag==10 and case=='cebra_time'
                          else 'heldout_sampling_pilot_seed_42' if lag==10
                          else 'heldout_sampling_time_lag_100ms_seed_42')/case
        else:
            folder=TIME/f'heldout_sampling_time_lag_multiseed/seed_{seed}/lag_{lag}/{case}'
        manifest=folder/'manifest.json'
        if not manifest.exists():
            continue
        m=json.loads(manifest.read_text(encoding='utf-8-sig'))
        history=folder/('training_loss.npy' if case=='cebra_time' else 'history.csv')
        if not history.is_file() or history.name not in m['artifacts'] or sha256(history)!=m['artifacts'][history.name]:
            raise ValueError(f'History provenance failure: {history}')
        if case=='cebra_time':
            values=np.load(history)
            df=pd.DataFrame({'step':np.arange(1,len(values)+1),'training_loss':values})
        else:
            df=pd.read_csv(history)
        if len(df)!=10000:
            raise ValueError(f'Incomplete history: {history}')
        df=df[(df.step==1)|(df.step%100==0)].copy()
        df['seed']=seed;df['lag_ms']=lag;df['method']=case;df['source']=str(history.relative_to(ROOT))
        histories.append(df)
    pd.concat(histories,ignore_index=True).to_csv(OUT/'NATIVE_TRAINING_CURVES.csv',index=False)
    (OUT/'AUDIT_PROTOCOL.json').write_text(json.dumps(dict(
        support='3H and ED8f manifests match exact trial_id/time_id between models',
        train_valid_test_disjoint='verified with assert_disjoint separately for active, passive, all',
        shuffle='ED8e local single field permuted across individual rows; direction does not preserve within-trial labels',
        direction_chance='8 equally likely classes 12.5%; empirical class balance is in DATASET_SPLITS.csv',
        window='[-5,+4] ms around labeled bin; pre-smoothed neural input, Gaussian SD 40 ms, noncausal',
        target='Soft Time Gaussian centered +lag; sigma 2 bins (2 ms); lag is not input length',
        model_selection='frozen checkpoints, ridge alpha on VALID, kNN36 fixed; TEST held-out for scoring',
        n_seed_46_runs=len(extra) if new.is_file() else 0,
        existing_curves='native train loss; do not compare loss levels across objectives'),indent=2),encoding='utf-8')
    print('Audit complete', len(summary), 'split records,',len(joined),'Time scores,',len(histories),'histories',flush=True)


if __name__=='__main__':
    main()
