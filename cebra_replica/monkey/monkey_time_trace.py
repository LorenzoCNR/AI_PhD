"""Render paired 100-ms Time traces from frozen full/reduced and CEBRA models."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch

from cebra_replica.monkey.monkey_matched import (
    ROOT, parse_output_dir, read, relative, trace_plot, trajectory_frame,
)
from codice.figura_2c_trial_safe import soft_trial_safe
from codice.figura_2c_trial_safe.run_monkey_time_sampling_pilot import DEVICE, prepared
from codice.figura_2c_trial_safe.score_monkey_time_sampling_pilot import as_unit, embed
from user_soft.data import assert_disjoint, sha256
from user_soft.monkey_data import load_test_for_export, load_train_validation
from user_soft.rat_runner import atomic_json
from sklearn.metrics import r2_score


def run(output_dir):
    torch.set_num_threads(2)
    root=ROOT/'results/figura_3/b/stime/soft_time'
    pilot=root/'heldout_sampling_time_lag_100ms_seed_42'
    folder=root/'heldout_full_time_100ms_multiseed/seed_42/full'
    manifest=read(folder/'manifest.json')
    cp=folder/'step_10000.pt'
    assert sha256(cp)==manifest['artifacts'][cp.name]
    assert manifest['steps']==10000 and manifest['time_offset']==100
    archive=pilot/'heldout_predictions_100ms.npz'
    assert sha256(archive)==read(pilot/'verified_sha256.json')[archive.name]
    support=read(root/'heldout_full_time_100ms_multiseed/provenance.json')['test_support']
    sampled=read(pilot/'sampled/manifest.json')
    assert sampled['steps']==manifest['steps'] and sampled['time_offset']==manifest['time_offset']
    for k in ('init_sha256','final_batch_rng_sha256','train_source_sha256'):
        assert manifest[k]==sampled[k]
    rows=load_train_validation(ROOT,'active')
    rows['test']=load_test_for_export(ROOT,'active')
    assert_disjoint(rows)
    a,b=rows['train'],rows['test']
    mask_a,mask_b=a.valid_mask,b.valid_mask
    assert hashlib.sha256(b.source_id[mask_b].tobytes()).hexdigest()==support['sha256']
    assert a.provenance['source_sha256']==manifest['train_source_sha256']
    model=soft_trial_safe.make_model('transformer',65,4,DEVICE).eval()
    state=torch.load(cp,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'])
    z_train=embed(model,a,prepared(a),mask_a)
    z_test=embed(model,b,prepared(b),mask_b)
    _,ix=cKDTree(as_unit(z_train)).query(as_unit(z_test),k=36,eps=0.,workers=2)
    full=a.position_xy[mask_a].astype(float)[ix].mean(1)
    target=dict(trial_id=b.trial_id[mask_b],time_id=b.time_id[mask_b],direction=b.direction[mask_b],
                position_xy=b.position_xy[mask_b])
    truth=np.asarray(target['position_xy'],dtype=float)
    archived=pd.read_csv(root/'heldout_full_time_100ms_multiseed/per_seed.csv').query('seed == 42 and case == "full_10000"').iloc[0]
    assert np.isclose(r2_score(truth,full),archived.knn36_position_xy_r2,atol=1e-6)
    with np.load(archive,allow_pickle=False) as p:
        np.testing.assert_array_equal(p['test_source_id'],b.source_id[mask_b])
        for key in ('trial_id','time_id','direction','position_xy'):
            np.testing.assert_array_equal(p[f'test_{key}'],target[key])
        existing={'CEBRA':p['cebra_time_100ms_knn36_xy'],'Soft Reduced':p['soft_sampled_time_100ms_knn36_xy']}
    values=dict(CEBRA=existing['CEBRA'],**{'Soft Full':full,'Soft Reduced':existing['Soft Reduced']})
    frame=pd.concat([trajectory_frame(target,y,k) for k,y in values.items()],ignore_index=True)
    trials=trace_plot(frame, 'FIGURE_3I_TIME_100MS_MATCHED', output_dir)
    frame.to_csv(output_dir / 'FIGURE_3I_TIME_100MS_POINTS.csv',index=False)
    atomic_json(output_dir / 'FIGURE_3I_TIME_100MS_MANIFEST.json',dict(seed=42,dimension=4,lag_ms=100,encoder_fits=0,
        updates=10000,models={'CEBRA':'CNN','Soft Full':'Transformer','Soft Reduced':'Transformer'},
        decoder='cosine kNN36 on common TRAIN support',test_support=support,displayed_trials=trials,
        sources={relative(x):sha256(x) for x in (archive,cp,folder/'manifest.json',pilot/'sampled/manifest.json')},
        test_metrics={k:dict(r2_xy=float(r2_score(truth,y)),position_error_cm=float(np.median(np.linalg.norm(truth-y,axis=1))))
                      for k,y in values.items()}))
    print('Time 100 ms: common support, 3 frozen conditions',flush=True)

def main():
    run(parse_output_dir(__doc__))


if __name__ == "__main__":
    main()
