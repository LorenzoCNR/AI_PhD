"""Recalculate TRAIN seed-pair consistency using the rat protocol."""
import itertools
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from cebra_replica.monkey.monkey_matched import matched, MODELS, DIMS, SEEDS, ROOT
from cebra_replica.rat_rebuild_1e_ed4_metrics_10seed import r2
from codice.figura_2c_trial_safe.temperature_preflight.analyze_preflight import geometry

OUT = ROOT / 'results/figura_3/campagna_finale'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, provenance, geometries = [], [], []
    with threadpool_limits(limits=1):
        for task, dim in itertools.product(('position', 'direction', 'ap'), DIMS):
            per_seed = {}
            for seed in SEEDS:
                arrays, sources, support = matched(task, dim, seed, 'train')
                per_seed[seed] = arrays
                provenance.append(dict(task=task, dimension=dim, seed=seed, support=support, sources=sources))
            for model in MODELS:
                base_ids = per_seed[SEEDS[0]][model]['id']
                for seed in SEEDS:
                    np.testing.assert_array_equal(base_ids, per_seed[seed][model]['id'])
                matrices = {seed: per_seed[seed][model]['embedding_raw'].astype(np.float64) for seed in SEEDS}
                for seed in SEEDS:
                    z=matrices[seed]
                    z=z/np.linalg.norm(z,axis=1,keepdims=True)
                    if dim == 3:
                        item=geometry(torch.from_numpy(z), None,
                            dict(task=task,dimension=dim,model=model,seed=seed), 'train')
                    else:
                        eigen=np.linalg.eigvalsh(np.cov(z,rowvar=False,ddof=0)).clip(min=0)
                        spectrum=eigen/eigen.sum()
                        nonzero=spectrum[spectrum>0]
                        rng=np.random.default_rng(42)
                        a=rng.integers(len(z),size=50000)
                        b=rng.integers(len(z)-1,size=len(a))
                        b+=b>=a
                        cosine=(z[a]*z[b]).sum(1).clip(-1,1)
                        item=dict(task=task,dimension=dim,model=model,seed=seed,split='train',
                            n_windows=len(z),mean_vector_norm=float(np.linalg.norm(z.mean(0))),
                            effective_rank=float(np.exp(-(nonzero*np.log(nonzero)).sum())),
                            cosine_mean=float(cosine.mean()),
                            angle_mean_deg=float(np.degrees(np.arccos(cosine)).mean()),
                            antipodal_fraction_cos_below_minus_0p9=float((cosine<-.9).mean()))
                    geometries.append(item)
                for seed, peer in itertools.permutations(SEEDS, 2):
                    score = r2(matrices[seed], matrices[peer])
                    records.append(dict(task=task, dimension=dim, model=model, seed=seed, peer_seed=peer,
                        split='train', n_rows=len(base_ids), consistency_r2=score,
                        support_sha256=hashlib.sha256(base_ids.astype('<i8').tobytes()).hexdigest()))
            print(f'Consistency {task} {dim}D complete', flush=True)
    frame = pd.DataFrame(records)
    assert len(frame) == len(MODELS)*3*len(DIMS)*20
    frame.to_csv(OUT/'CONSISTENCY_ORDERED_PAIRS.csv', index=False)
    summary = []
    for (task, dim, model), group in frame.groupby(['task', 'dimension', 'model']):
        values = group.consistency_r2.to_numpy()
        summary.append(dict(task=task, dimension=dim, model=model, n_pairs=len(values),
            mean=float(values.mean()), std_population=float(values.std(ddof=0)),
            median=float(np.median(values)), q25=float(np.quantile(values,.25)), q75=float(np.quantile(values,.75)),
            D_C=float(np.sqrt(np.mean((1-values)**2)))))
    pd.DataFrame(summary).to_csv(OUT/'CONSISTENCY_SUMMARY.csv', index=False)
    pd.DataFrame(geometries).to_csv(OUT/'GEOMETRY_TRAIN.csv',index=False)
    (OUT/'CONSISTENCY_PROVENANCE.json').write_text(json.dumps(dict(
        scope='3H TRAIN, same trial/time IDs in all models and seeds',
        method='sklearn LinearRegression with intercept and uniform-average R2, fit and evaluate TRAIN',
        ordered_pairs=20, dependent_pairs=True, D_C='sqrt(mean((1-C)**2))', sources=provenance),
        indent=2), encoding='utf-8')
    print('Consistency complete', len(frame), flush=True)


if __name__ == '__main__':
    main()
