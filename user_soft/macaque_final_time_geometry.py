"""Consistency, geometry and cost for existing frozen Time checkpoints."""
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from user_soft.data import assert_disjoint
from user_soft.monkey_data import load_train_validation, load_test_for_export
from user_soft.macaque_final_timecourse import ROOT, OUT, SEEDS, source_folder, load_time_embeddings
from codice.figura_2c_trial_safe import run_monkey_time_sampling_pilot as soft
from cebra_replica.rat_rebuild_1e_ed4_metrics_10seed import r2


def main():
    rows=load_train_validation(ROOT,'active')
    rows['test']=load_test_for_export(ROOT,'active')
    assert_disjoint(rows)
    prep={s:soft.prepared(rows[s]) for s in ('train','valid','test')}
    pairs=[]; geometry=[]; cost=[]; refs=[]
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for lag in (10,100):
            cases=('cebra_time','sampled','full') if lag==100 else ('cebra_time','sampled')
            for case in cases:
                embeddings={}
                for seed in SEEDS:
                    arrays,source=load_time_embeddings(seed,case,lag,rows,prep)
                    z=arrays['train'].astype('float64')
                    embeddings[seed]=z
                    z=z/np.linalg.norm(z,axis=1,keepdims=True)
                    eigen=np.linalg.eigvalsh(np.cov(z,rowvar=False,ddof=0)).clip(min=0)
                    spectrum=eigen/eigen.sum();nonzero=spectrum[spectrum>0]
                    rng=np.random.default_rng(42)
                    a=rng.integers(len(z),size=50000)
                    b=rng.integers(len(z)-1,size=len(a));b+=b>=a
                    cosine=(z[a]*z[b]).sum(1).clip(-1,1)
                    geometry.append(dict(lag_ms=lag,case=case,seed=seed,split='train',
                        n_windows=len(z),dimension=4,effective_rank=float(np.exp(-(nonzero*np.log(nonzero)).sum())),
                        mean_vector_norm=float(np.linalg.norm(z.mean(0))),cosine_mean=float(cosine.mean()),
                        angle_mean_deg=float(np.degrees(np.arccos(cosine)).mean()),
                        antipodal_fraction_cos_below_minus_0p9=float((cosine<-.9).mean())))
                    manifest=json.loads((source_folder(seed,case,lag)/'manifest.json').read_text(encoding='utf-8-sig'))
                    cost.append(dict(lag_ms=lag,case=case,seed=seed,
                        active_seconds=manifest.get('active_seconds'),wall_seconds=manifest.get('wall_seconds'),
                        gpu_peak_allocated_bytes=manifest.get('gpu_peak_allocated_bytes'),
                        mean_distinct_encoded=manifest.get('mean_distinct_encoded'),
                        mean_full_union=manifest.get('mean_full_union'),
                        manifest=str((source_folder(seed,case,lag)/'manifest.json').relative_to(ROOT))))
                    refs.append(dict(lag_ms=lag,case=case,seed=seed,**source))
                ids=rows['train'].source_id[rows['train'].valid_mask]
                digest=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
                for seed,peer in itertools.permutations(SEEDS,2):
                    pairs.append(dict(lag_ms=lag,case=case,seed=seed,peer_seed=peer,split='train',
                        n_rows=len(ids),support_sha256=digest,consistency_r2=r2(embeddings[seed],embeddings[peer])))
                print('Time geometry/consistency',case,lag,flush=True)
    df=pd.DataFrame(pairs);df.to_csv(OUT/'TIME_CONSISTENCY_ORDERED_PAIRS.csv',index=False)
    summary=[]
    for (lag,case),g in df.groupby(['lag_ms','case']):
        v=g.consistency_r2.to_numpy()
        summary.append(dict(lag_ms=lag,case=case,n_pairs=len(v),mean=float(v.mean()),
            std_population=float(v.std()),median=float(np.median(v)),D_C=float(np.sqrt(np.mean((1-v)**2)))))
    pd.DataFrame(summary).to_csv(OUT/'TIME_CONSISTENCY_SUMMARY.csv',index=False)
    pd.DataFrame(geometry).to_csv(OUT/'TIME_GEOMETRY_TRAIN.csv',index=False)
    pd.DataFrame(cost).to_csv(OUT/'TIME_EFFICIENCY_BY_SEED.csv',index=False)
    (OUT/'TIME_GEOMETRY_PROVENANCE.json').write_text(json.dumps(dict(
        support='same TRAIN source IDs, 4D active; 20 ordered seed pairs are dependent',
        consistency='same rat linear regression and R2, fit and evaluate TRAIN',
        effective_rank='exp(entropy(normalized eigenvalues of covariance of unit embedding))',
        occupancy='not applicable: existing equal-area 288-cell metric is defined in 3D',
        speed='training processes may have differed; fields missing in historical manifests remain missing',
        sources=refs),indent=2),encoding='utf-8')
    print('Time consistency and geometry complete',flush=True)


if __name__=='__main__':
    main()
