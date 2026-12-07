"""Queue full-recording reduced Position + Direction fits after the 1E campaign."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
import torch
from filelock import FileLock

from user_soft.behavior_only_runner import SPECS
from user_soft.data import sha256
from user_soft.full_recording_runner import load_full_recording
from user_soft.loss import fit_distance_scales
from user_soft.rat_runner import atomic_json, now
from . import run_achilles_reduced_sampling as sampling
from . import run_time_soft as temporal
from . import soft_trial_safe as encoder

ROOT=sampling.ROOT
OUT=ROOT/'results/figura_1/fig1d_ext3/stime_soft_position_direction_ridotto'
PRIOR=ROOT/'results/stime_condivise_1e_ext4_2d/sampling_ridotto/campaign_state.json'
RATS=('achilles','buddy','cicero','gatsby')
DEVICE=torch.device('cuda:0')


def fit(rat,arch,data,source_path):
    folder=OUT/'fits'/rat/arch/'seed_42'
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'manifest.json'
    if done.exists():
        record=json.loads(done.read_text(encoding='utf-8'))
        if record['steps']!=10000 or any(sha256(folder/name)!=digest for name,digest in record['artifacts'].items()):
            raise ValueError(f'Incompatible saved fit: {folder}')
        return
    scales=fit_distance_scales(data,SPECS,split='full_recording',source_ids=data['source_id'])
    scale=scales['scales'][0]['scale']
    config=dict(rat=rat,architecture=arch,condition='direction_position',seed=42,steps=10000,
                source_sha256=sha256(source_path),prepared_hash=encoder._data_hash(data,{}),
                batch=512,anchors=256,shared_candidates=256,dimension=3,embedding_temperature=1.,
                metadata_temperature=.5,learning_rate=.0003,optimizer='Adam',input_policy='legacy_concat',
                fit_scope='full_recording',scales=scales,runner_sha256=sha256(__file__),sampler_sha256=sha256(sampling.__file__))
    torch.manual_seed(42)
    model=encoder.make_model(arch,data['windows'].shape[-1],3,DEVICE)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    generator=torch.Generator().manual_seed(42)
    draw_rng=torch.Generator(device=DEVICE).manual_seed(42042)
    gpu={key:value.to(DEVICE) for key,value in data.items()}
    checkpoint=folder/'checkpoint.pt'
    start=0; elapsed=0.; history=[]
    if checkpoint.exists():
        state=encoder._read_checkpoint(checkpoint)
        if state['config']!=config: raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        generator.set_state(state['generator']);draw_rng.set_state(state['draw_rng'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        start=state['step'];elapsed=state['elapsed'];history=state['history']
    torch.cuda.synchronize(DEVICE);started=time.perf_counter();pending=[]
    model.train()
    for step in range(start+1,10001):
        batch=sampling.make_batch(data,None,generator)
        optimizer.zero_grad(set_to_none=True)
        loss,encoded,candidates=sampling.reduced(model,gpu,batch,'direction_position',10,scale,draw_rng)
        loss.backward();optimizer.step();pending.append((loss.detach(),encoded,candidates))
        if step%500==0:
            values=torch.stack([v[0] for v in pending]).cpu().tolist()
            if not all(np.isfinite(values)): raise FloatingPointError(folder)
            elapsed+=time.perf_counter()-started
            for value,(_,n,k) in zip(values,pending):
                history.append(dict(update=len(history)+1,sampled_loss=value,encoded=n,candidates=k))
            pending.clear()
            encoder._save_checkpoint(checkpoint,dict(config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),
                step=step,elapsed=elapsed,history=history,generator=generator.get_state(),draw_rng=draw_rng.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
            sampling.original.write_csv(folder/'training_history.csv',history)
            print(f'{rat} {arch} update {step}/10000 sampled_ce={np.mean(values):.6f} seconds={elapsed:.1f}',flush=True)
            torch.cuda.synchronize(DEVICE);started=time.perf_counter()
    use=dict(data);use['windows']=data['legacy_windows']
    temporal.export(model,use,folder/'embedding_full.npz')
    with np.load(folder/'embedding_full.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['source_id'],data['source_id'].numpy())
        if not np.isfinite(a['embedding_unit']).all():raise ValueError('Nonfinite embedding')
    artifacts={p.name:sha256(p) for p in (checkpoint,folder/'training_history.csv',folder/'embedding_full.npz')}
    atomic_json(done,dict(status='complete',steps=10000,config=config,training_seconds=elapsed,artifacts=artifacts))


def render(rat):
    sys.path.insert(0,str(ROOT/'cebra_replica'))
    import rat_fig1d_ed3_layout as layout
    raw=np.asarray(joblib.load(ROOT/'data/rat_hippocampus'/f'{rat}.jl')['position'],dtype=np.float32)
    campaign=json.loads((layout.source.source.SOFT/'CAMPAIGN_STATE.json').read_text(encoding='utf-8'))
    panels,records=layout.soft_panels(rat,'reduced',raw,campaign)
    if len(panels)!=4:raise RuntimeError(f'Expected four reduced panels: {rat}')
    targets=[]
    if rat=='achilles':
        path=layout.BASE/'figure_1d/soft/ridotto/ACHILLES';layout.draw_soft(panels,rat,path,True);targets.append(path)
    path=layout.BASE/'figure_ext3/soft/ridotto'/rat.capitalize();layout.draw_soft(panels,rat,path,True,heading='Extended Data Figure 3');targets.append(path)
    audit=ROOT/'audits/fig1d_ext3_layout_2026-11-26.json'
    data=json.loads(audit.read_text(encoding='utf-8'))
    data[rat]['soft_ridotto']={'panels':records,'outputs':[str(p.relative_to(ROOT)) for p in targets]}
    atomic_json(audit,data)
    print(f'{rat}: plot aggiornati',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    with FileLock(OUT/'campaign.lock',timeout=0):
        state=dict(status='queued',pid=os.getpid(),total=8,completed=0,current=None,updated=now())
        atomic_json(OUT/'campaign_state.json',state)
        print('In attesa del completamento della campagna 1E/Ext4',flush=True)
        try:
            while True:
                previous=json.loads(PRIOR.read_text(encoding='utf-8'))
                if previous['status'] in ('complete','partial') and previous['completed']==previous['total']:break
                if previous['status'] in ('failed','partial') or not psutil.pid_exists(previous['pid']):
                    raise RuntimeError(f'Campagna precedente non completata: {previous}')
                time.sleep(15)
            state.update(status='running',updated=now());atomic_json(OUT/'campaign_state.json',state)
            for rat in RATS:
                rows,source_path=load_full_recording(rat)
                data=temporal.prepare_windows({key:getattr(rows,key) for key in ('neural','behavior',*temporal.ROW_FIELDS)})
                neural=torch.as_tensor(rows.neural)
                centers=torch.arange(len(neural)).clamp(5,len(neural)-5)
                data['legacy_windows']=neural[centers[:,None]+torch.arange(-5,5)]
                for arch in ('cnn','transformer'):
                    state.update(current=dict(rat=rat,architecture=arch),updated=now());atomic_json(OUT/'campaign_state.json',state)
                    print(f'START {state["completed"]+1}/8 {rat} {arch}',flush=True)
                    fit(rat,arch,data,source_path)
                    state.update(completed=state['completed']+1,updated=now());atomic_json(OUT/'campaign_state.json',state)
                render(rat)
            atomic_json(OUT/'campaign_state.json',dict(state,status='complete',current=None,updated=now()))
        except BaseException as error:
            atomic_json(OUT/'campaign_state.json',dict(state,status='failed',error=repr(error),updated=now()))
            raise


if __name__=='__main__':main()
