import csv,json
import numpy as np
import torch
from filelock import FileLock
from user_soft.monkey_data import load_train_validation,load_test_for_export
from user_soft.data import assert_disjoint
from user_soft.rat_runner import atomic_json
from codice.figura_2c_trial_safe import run_monkey_time_sampling_pilot as s,soft_trial_safe
from codice.figura_2c_trial_safe.run_time_soft import TimeSoftSampler
from codice.figura_2c_trial_safe.score_monkey_time_sampling_pilot import embed,fit_decoders,predictions,metrics
from codice.figura_2c_trial_safe.prepare_data import PROJECT,sha256

out=s.OUTPUT/'heldout_full_time_100ms_multiseed'
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
with FileLock(str(out/'campaign.lock'),timeout=0):
 rows=load_train_validation(PROJECT,'active'); data={k:s.prepared(v) for k,v in rows.items()}
 sampler=TimeSoftSampler(data['train']['time_id'],data['train']['trial_id'],time_offset=100)
 for seed in (42,43,44,45):
  ref=s.OUTPUT/('heldout_sampling_time_lag_100ms_seed_42/sampled' if seed==42 else f'heldout_sampling_time_lag_multiseed/seed_{seed}/lag_100/sampled')
  record=json.loads((ref/'manifest.json').read_text())
  assert all(sha256(ref/k)==v for k,v in record['artifacts'].items())
  print(f'START FULL seed={seed}',flush=True)
  fit=s.fit('full',data['train'],sampler,rows['train'].provenance['source_sha256'],record['active_seconds'],time_offset=100,output_root=out/f'seed_{seed}',seed=seed)
  assert fit['init_sha256']==record['init_sha256'] and fit['final_batch_rng_sha256']==record['final_batch_rng_sha256']
 print('TRAINING COMPLETE',flush=True)
 masks={k:r.valid_mask for k,r in rows.items()}; ty=rows['train'].position_xy[masks['train']].astype(float); td=rows['train'].direction[masks['train']]; vy=rows['valid'].position_xy[masks['valid']].astype(float)
 evaluators=[]
 for seed in (42,43,44,45):
  folder=out/f'seed_{seed}'/'full'; rec=json.loads((folder/'manifest.json').read_text())
  assert all(sha256(folder/k)==v for k,v in rec['artifacts'].items())
  for label,step in [('matched_time',rec['matched_full_step']),('full_10000',10000)]:
   checkpoint=torch.load(folder/f'step_{step:05d}.pt',weights_only=True,map_location='cpu')
   model=soft_trial_safe.make_model('transformer',65,4,s.DEVICE).eval();model.load_state_dict(checkpoint['model'])
   tz=embed(model,rows['train'],data['train'],masks['train']);vz=embed(model,rows['valid'],data['valid'],masks['valid'])
   decoder=fit_decoders(tz,ty,vz,vy);evaluators.append((seed,label,step,checkpoint['active_seconds'],model,decoder))
 rows['test']=load_test_for_export(PROJECT,'active');assert_disjoint(rows);test=rows['test']; mask=test.valid_mask; data_test=s.prepared(test)
 import hashlib
 old=json.loads((s.OUTPUT/'heldout_sampling_time_lag_100ms_seed_42/results.json').read_text())
 assert hashlib.sha256(test.source_id[mask].tobytes()).hexdigest()==old['support']['test']['sha256']
 result=[]
 with (s.OUTPUT/'heldout_sampling_time_lag_multiseed/per_seed.csv').open(newline='',encoding='utf-8') as f:
  for row in csv.DictReader(f):
   if row['model']=='soft_sampled_time' and int(row['lag_ms'])==100:
    result.append(dict(seed=int(row['seed']),case='sampled_10000',step=10000,seconds=float(row['training_seconds']),**{k:float(v) for k,v in row.items() if k.startswith(('knn36_','ridge_'))}))
 for seed,label,step,seconds,model,decoder in evaluators:
  z=embed(model,test,data_test,mask);scores=metrics(test.position_xy[mask],test.direction[mask],*predictions(decoder,z,ty,td));result.append(dict(seed=seed,case=label,step=step,seconds=seconds,**scores))
 with (out/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
 summary=[]
 for case in ('sampled_10000','matched_time','full_10000'):
  subset=[r for r in result if r['case']==case];row=dict(case=case,n=len(subset))
  for key in ('step','seconds','knn36_position_xy_r2','knn36_median_euclidean_position_error_cm','knn36_direction_balanced_accuracy','ridge_position_xy_r2'):
   values=np.array([r[key] for r in subset]);row[key+'_mean']=float(values.mean());row[key+'_std']=float(values.std(ddof=1))
  summary.append(row)
 with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 atomic_json(out/'provenance.json',dict(seeds=[42,43,44,45],lag_ms=100,test_support=old['support']['test'],files={n:sha256(out/n) for n in ('summary.csv','per_seed.csv')}))
 print((out/'summary.csv').read_text(),flush=True)
