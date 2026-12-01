from pathlib import Path
import csv, json
import numpy as np
import torch
from filelock import FileLock
from user_soft.monkey_data import load_train_validation, load_test_for_export
from user_soft.data import assert_disjoint
from user_soft.rat_runner import atomic_json
from codice.figura_2c_trial_safe import run_monkey_time_sampling_pilot as soft, run_monkey_heldout_cebra as ceb, soft_trial_safe
from codice.figura_2c_trial_safe.run_time_soft import TimeSoftSampler
from codice.figura_2c_trial_safe.score_monkey_time_sampling_pilot import embed,fit_decoders,predictions,metrics
from codice.figura_2c_trial_safe.prepare_data import PROJECT,sha256

out=soft.OUTPUT/'heldout_sampling_time_lag_multiseed'
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
with FileLock(str(out/'campaign.lock'),timeout=0):
 rows=load_train_validation(PROJECT,'active')
 data={s:soft.prepared(r) for s,r in rows.items()}
 for seed in (43,44,45):
  for lag in (10,100):
   sampler=TimeSoftSampler(data['train']['time_id'],data['train']['trial_id'],time_offset=lag)
   folder=out/f'seed_{seed}'/f'lag_{lag}'
   print(f'RUN seed={seed} lag={lag} CEBRA',flush=True)
   ceb.fit('cebra_time',rows['train'],folder/'cebra_time',soft.STEPS,time_offset=lag,seed=seed)
   print(f'RUN seed={seed} lag={lag} SOFT',flush=True)
   soft.fit('sampled',data['train'],sampler,rows['train'].provenance['source_sha256'],time_offset=lag,output_root=folder,seed=seed)
 print('ALL FITS COMPLETE',flush=True)
 masks={s:r.valid_mask for s,r in rows.items()}
 train_y=rows['train'].position_xy[masks['train']].astype(float); train_d=rows['train'].direction[masks['train']]
 valid_y=rows['valid'].position_xy[masks['valid']].astype(float)
 evaluators=[]
 for seed in (43,44,45):
  for lag in (10,100):
   folder=out/f'seed_{seed}'/f'lag_{lag}'
   for name in ('cebra_time','sampled'):
    manifest=json.loads((folder/name/'manifest.json').read_text())
    assert all(sha256(folder/name/k)==v for k,v in manifest['artifacts'].items())
    if name=='cebra_time':
     model=ceb.new_encoder().eval(); state=torch.load(folder/name/'encoder.pt',weights_only=True,map_location='cpu')
    else:
     model=soft_trial_safe.make_model('transformer',65,4,soft.DEVICE).eval(); state=torch.load(folder/name/'step_10000.pt',weights_only=True,map_location='cpu')['model']
    model.load_state_dict(state); assert soft.model_hash(model)==manifest['final_sha256']
    train_z=embed(model,rows['train'],data['train'],masks['train']); valid_z=embed(model,rows['valid'],data['valid'],masks['valid'])
    decoder=fit_decoders(train_z,train_y,valid_z,valid_y)
    evaluators.append((seed,lag,name,model,decoder,manifest['active_seconds']))
 rows['test']=load_test_for_export(PROJECT,'active'); assert_disjoint(rows)
 test=rows['test']; mask=test.valid_mask; test_data=soft.prepared(test)
 previous=json.loads((soft.OUTPUT/'heldout_sampling_time_lag_100ms_seed_42'/'results.json').read_text())
 import hashlib
 assert hashlib.sha256(test.source_id[mask].tobytes()).hexdigest()==previous['support']['test']['sha256']
 result=[]
 for name in ('cebra_time','soft_sampled_time'):
  for lag in (10,100):
   r=previous['cases'][name+f'_{lag}ms']; result.append(dict(seed=42,lag_ms=lag,model=name,training_seconds=r['training_seconds'],**r['test']))
 for seed,lag,name,model,decoder,seconds in evaluators:
  z=embed(model,test,test_data,mask)
  scores=metrics(test.position_xy[mask],test.direction[mask],*predictions(decoder,z,train_y,train_d))
  result.append(dict(seed=seed,lag_ms=lag,model='cebra_time' if name=='cebra_time' else 'soft_sampled_time',training_seconds=seconds,**scores))
 with (out/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
 summary=[]
 for model in ('cebra_time','soft_sampled_time'):
  for lag in (10,100):
   subset=[r for r in result if r['model']==model and r['lag_ms']==lag]
   row=dict(model=model,lag_ms=lag,seeds='42,43,44,45',n=4)
   for key in ('knn36_position_xy_r2','knn36_median_euclidean_position_error_cm','knn36_direction_balanced_accuracy','ridge_position_xy_r2','ridge_median_euclidean_position_error_cm','training_seconds'):
    values=np.array([r[key] for r in subset]);row[key+'_mean']=float(values.mean());row[key+'_std']=float(values.std(ddof=1))
   summary.append(row)
 with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 atomic_json(out/'provenance.json',dict(seeds=[42,43,44,45],lags=[10,100],test_support=previous['support']['test'],split='same frozen train/valid/test',seed42_source=str(soft.OUTPUT/'heldout_sampling_time_lag_100ms_seed_42'/'results.json'),files={n:sha256(out/n) for n in ('per_seed.csv','summary.csv')}))
 print((out/'summary.csv').read_text(),flush=True)
