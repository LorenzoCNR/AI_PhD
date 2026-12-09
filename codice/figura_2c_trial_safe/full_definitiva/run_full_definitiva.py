"""Verify and complete the existing Full temporal protocol, keeping archives immutable."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from codice.figura_2c_trial_safe import run_achilles_time_soft_2d as original
from codice.figura_2c_trial_safe import run_fig1e_ed4_full as legacy
from codice.figura_2c_trial_safe import run_fig1e_ed4_reduced as reduced
from codice.figura_2c_trial_safe import run_time_soft as temporal
from user_soft.data import sha256, load_official_splits
from cebra_replica import rat_rebuild_1e_ed4_metrics_10seed as metrics
from user_soft.loss import fit_distance_scales
from user_soft.rat_runner import atomic_json, now

ROOT=original.ROOT
OUT=ROOT/'results/stime_condivise_1e_ext4_2d/full_definitiva'
MODELS={(mode,arch):name for mode,arch,name in original.MODELS}
SPLITS=('train','valid','test')
STEPS=(500,1000,2000,5000,10000)
DEVICE=original.DEVICE
PAST=ROOT/'results/rat_paper_fig1e_ed4_10seed_v2'
STATE=OUT/'CAMPAIGN_STATUS.json'
MANIFEST=OUT/'CAMPAIGN_MANIFEST.json'
CORE=(Path(original.__file__),Path(legacy.__file__),Path(temporal.__file__),Path(reduced.sampling.__file__),ROOT/'user_soft/loss.py')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def local(path):
    return path.relative_to(ROOT).as_posix()


def full_folder(rat,seed,mode,arch,fold,where=None):
    if where is not None:
        return original.cell_directory(where/rat,seed,fold,mode,arch)
    if rat=='achilles':
        return original.cell_directory(original.OUTPUT,seed,fold,mode,arch)
    return original.cell_directory(legacy.OUTPUT/rat,seed,fold,mode,arch)


def behavior_folder(rat,seed,arch,fold):
    return PAST/'soft_embedding_exports_v1/direction_position'/arch/'stage02_embedding'/rat/f'fold_{fold}/soft_v1_stable/seed_{seed}'


def train_inputs(prepared,mode):
    return {k:v for k,v in prepared['train'].items() if k!='legacy_windows' and (k!='behavior' or mode=='time_behavior_soft')}


def train_config(train,mode,arch,seed):
    if arch=='cnn':
        enc=dict(encoder='offset10-model',hidden_units=32)
    else:
        cfg=temporal.soft_trial_safe.transformer_runner.frozen_config('trial_safe',0,seed,'soft_v1_stable')
        enc=dict(encoder=cfg['architecture'],transformer_settings=cfg['transformer_settings'])
    value=dict(mode=mode,architecture=arch,seed=seed,embedding_dim=3,temperature=1.,time_offset=10,
        time_sigma=2.,batch_size=512,optimizer='Adam',learning_rate=3e-4,n_features=train['windows'].shape[-1],
        device='cuda:0',torch_version=str(torch.__version__),data_sha256=temporal.soft_trial_safe._data_hash(train,{}),**enc)
    if mode=='time_behavior_soft':
        specs=temporal.BEHAVIOR_SPECS
        scales=fit_distance_scales(train,specs,split='train',source_ids=train['source_id'])
        value.update(behavior_specs=specs,behavior_scales=scales,metadata_temperature=.5,
                     target_weights=dict(time=.5,behavior=.5))
    return value


def check_pytorch_config(actual,expected,path):
    if actual!=expected:
        keys=[key for key in set(actual)|set(expected) if actual.get(key)!=expected.get(key)]
        raise ValueError(f'Checkpoint protocol differs at {path}: {keys}')


def steps_at(folder):
    return {int(p.stem.split('_')[1]):p for p in (folder/'checkpoints').glob('step_*.pt')}


def read_fixed_checkpoint(path,expected,step=None):
    saved=temporal.soft_trial_safe._read_checkpoint(path)
    check_pytorch_config(saved['config'],expected,path)
    if len(saved['losses'])!=saved['step'] or (step is not None and saved['step']!=step):
        raise ValueError(f'Unexpected checkpoint update: {path}')
    return saved


def check_embeddings(folder,prepared,check_labels=True):
    hashes={}
    for split in SPLITS:
        path=folder/f'{split}_embedding.npz'
        data=prepared[split]
        with np.load(path,allow_pickle=False) as a:
            for field in ('source_id','trial_id','time_id'):
                if field in a:
                    np.testing.assert_array_equal(a[field],data[field].numpy())
                elif field=='source_id':
                    raise ValueError(f'Missing source_id: {path}')
            if check_labels and 'behavior' in a:
                np.testing.assert_array_equal(a['behavior'],data['behavior'].numpy())
            z=a['embedding_unit'] if 'embedding_unit' in a else a['embedding']
            if z.shape!=(len(data['source_id']),3) or not np.isfinite(z).all():
                raise ValueError(f'Invalid embeddings: {path}')
            if 'embedding_unit' in a:
                np.testing.assert_allclose(np.linalg.norm(z,axis=1),1.,atol=2e-5)
        hashes[split]=sha256(path)
    return hashes


def check_reference(folder,prepared,expected):
    record=read(folder/'decoding.json')
    check_pytorch_config(record['config'],expected,folder)
    for name,digest in record['artifacts'].items():
        if sha256(folder/name)!=digest:
            raise ValueError(f'Historical Full artifact hash mismatch: {folder/name}')
    milestones=steps_at(folder)
    if set(milestones)!=set(STEPS):
        raise ValueError(f'Historical Full milestones differ: {folder}')
    for step,path in milestones.items():
        read_fixed_checkpoint(path,expected,step)
    return dict(folder=local(folder),steps=sorted(milestones),
        embedding_sha256=check_embeddings(folder,prepared),config_sha256=hashlib.sha256(
        json.dumps(expected,sort_keys=True).encode()).hexdigest())


def check_behavior(folder,prepared,rat,seed,arch,fold):
    export_file=folder/'EXPORT_CELL_MANIFEST.json'
    export=read(export_file)
    checkpoint=ROOT/export['checkpoint_path']
    cfg=export['fit_config']
    expected=dict(seed=seed,fold=fold,rat=rat,embedding_temperature=1.,metadata_temperature=.5,
        batch_size=512,learning_rate=3e-4,output_dimension=3,input_policy='legacy_concat',max_updates=10000)
    if any(cfg.get(k)!=v for k,v in expected.items()) or export['architecture']!=arch or export['actual_updates']!=10000:
        raise ValueError(f'Behavior protocol differs: {export_file}')
    if sha256(checkpoint)!=export['checkpoint_sha256']:
        raise ValueError(f'Behavior checkpoint hash mismatch: {checkpoint}')
    return dict(folder=local(folder),checkpoint=local(checkpoint),checkpoint_sha256=export['checkpoint_sha256'],
                embedding_sha256=check_embeddings(folder,prepared),input_policy=cfg['input_policy'])


def smoke(rat,prepared,arch):
    folder=OUT/'smoke'/rat/arch
    path=folder/'checkpoint.pt'
    info=folder/'RESULT.json'
    if info.exists():
        return read(info)
    train=train_inputs(prepared[0],'time_behavior_soft')
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    start=time.monotonic()
    _,config,losses,eligible=temporal.fit(train,steps=3,seed=42,device=DEVICE,architecture=arch,
        mode='time_behavior_soft',checkpoint_path=path)
    torch.cuda.synchronize(DEVICE)
    read_fixed_checkpoint(path,config,3)
    result=dict(rat=rat,architecture=arch,fold=0,mode='time_behavior_soft',steps=3,eligible=eligible,
        seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE),losses=losses)
    assert np.isfinite(losses).all()
    atomic_json(info,result)
    torch.cuda.empty_cache()
    return result


def preflight():
    OUT.mkdir(parents=True, exist_ok=True)
    legacy.existing_achilles()
    state=read(reduced.OUT/'campaign_state.json')
    if state['status']!='complete' or state['completed']+state['reused']!=480:
        raise ValueError('Reduced temporal archive is incomplete')
    cells=[]
    smoke_results=[]
    references={}
    baseline_support=[]
    for rat in reduced.RATS:
        folds,hashes=original.prepare_folds(rat)
        references.update(hashes)
        reduced_hashes={}
        for fold,data in folds.items():
            raw=load_official_splits(ROOT,rat,fold)['train']
            neural=torch.as_tensor(raw.neural)
            centers=torch.arange(len(neural)).clamp(5,len(neural)-5)
            legacy_windows=neural[centers[:,None]+torch.arange(-5,5)]
            reduced_hashes[fold]=temporal.soft_trial_safe._data_hash(dict(data['train'],legacy_windows=legacy_windows),{})
        for method,kind,variant in metrics.METHODS:
            if kind=='soft':
                continue
            for split in SPLITS:
                z,y,ids,path,digest=metrics.resolve(kind,variant,rat,0,42,split)
                reference=folds[0][split]
                assert np.isin(ids,reference['source_id'].numpy()).all()
                mapping={value:i for i,value in enumerate(reference['source_id'].numpy())}
                np.testing.assert_array_equal(y,reference['behavior'].numpy()[[mapping[i] for i in ids]])
                baseline_support.append(dict(rat=rat,method=method,split=split,rows=len(ids),dimension=z.shape[1],path=path,sha256=digest))
        if rat!='achilles':
            for arch in reduced.ARCHES:
                smoke_results.append(smoke(rat,folds,arch))
        for mode,arch in MODELS:
            for fold in original.FOLDS:
                data=folds[fold]
                train=train_inputs(data,mode)
                for seed in original.SEEDS:
                    expected=train_config(train,mode,arch,seed)
                    folder=full_folder(rat,seed,mode,arch,fold)
                    if (folder/'decoding.json').exists():
                        full=check_reference(folder,data,expected)
                    elif rat=='achilles':
                        raise ValueError(f'Missing reference Achilles fit: {folder}')
                    else:
                        full=None
                    partial=None
                    if full is None and (folder/'checkpoint.pt').exists():
                        saved=read_fixed_checkpoint(folder/'checkpoint.pt',expected)
                        if not set(step for step in STEPS if step<=saved['step'])<=set(steps_at(folder)):
                            raise ValueError(f'Cannot resume without historical milestones: {folder}')
                        partial=dict(folder=local(folder),step=saved['step'],sha256=sha256(folder/'checkpoint.pt'))
                    rd=reduced.fit_folder(rat,seed,mode,arch,fold)
                    result=read(rd/'result.json')
                    rc=temporal.soft_trial_safe._read_checkpoint(rd/'checkpoint.pt')
                    model_keys=dict(seed=seed,fold=fold,mode=mode,architecture=arch,delta=10,steps=10000)
                    if rc['step']!=10000 or len(rc['history'])!=10000 or any(
                            result[k]!=v or rc['config'][k]!=v for k,v in model_keys.items()):
                        raise ValueError(f'Incompatible Reduced fit: {rd}')
                    if rc['config']['source_sha256'] != reduced_hashes[fold]:
                        raise ValueError(f'Reduced training input hash differs: {rd}')
                    red=dict(folder=local(rd),checkpoint_sha256=sha256(rd/'checkpoint.pt'),
                        embedding_sha256=check_embeddings(rd,data),source_sha256=rc['config']['source_sha256'])
                    cells.append(dict(rat=rat,seed=seed,fold=fold,mode=mode,architecture=arch,full=full,reduced=red,partial=partial))
        for arch,fold,seed in itertools.product(reduced.ARCHES,original.FOLDS,original.SEEDS):
            behavior=check_behavior(behavior_folder(rat,seed,arch,fold),folds[fold],rat,seed,arch,fold)
            cells.append(dict(rat=rat,seed=seed,fold=fold,mode='direction_position',architecture=arch,full=behavior,reduced=None,partial=None))
        print(f'{rat}: verified Full/Reduced supports, configurations and final artifacts',flush=True)
    total_reusable=sum(c['full'] is not None and c['rat']!='achilles' and c['mode']!='direction_position' for c in cells)
    manifest=dict(status='validated',rat_definitions=list(reduced.RATS),total_other_rats=360,
        reusable_other_rats=total_reusable,new_full_required=360-total_reusable,
        achilles_full_reused=120,behavior_full_reused=240,reduced_temporal_reused=480,
        core_sha256={local(p):sha256(p) for p in CORE},reference_sha256=references,
        full_protocol=dict(temperature=1.,metadata_temperature=.5,offset=10,sigma=2.,hybrid=[.5,.5],
            hidden_units=32,embedding_dim=3,batch_anchors=512,learning_rate=3e-4,optimizer='Adam',
            steps=10000,seeds=list(original.SEEDS),folds=list(original.FOLDS)),
        decoding_protocol='Fit cosine kNN on TRAIN; choose each k on VALID for its own endpoint; score TEST.',
        differences=['Archived Behavior Full uses legacy_concat windows. It is a separately annotated historical reference.',
            'Reduced changes denominator estimation and target estimation, including a drawn time positive and shared-sample renormalization for behavior.',
            'Full uses the candidate union from original TimeSoftSampler; reduced encoded windows exclude unused candidate slots.'],
        baseline_seed42_fold0_support=baseline_support,smoke=smoke_results,cells=cells)
    atomic_json(MANIFEST,manifest)
    print(f'Preflight passed: {total_reusable} non-Achilles Full reusable, {360-total_reusable} remaining',flush=True)


def worker(rat,seed,mode,arch,fold):
    source=full_folder(rat,seed,mode,arch,fold)
    folder=full_folder(rat,seed,mode,arch,fold,OUT/'new_full')
    folder.mkdir(parents=True,exist_ok=True)
    prepared,_=original.prepare_folds(rat)
    data=prepared[fold]
    train=train_inputs(data,mode)
    expected=train_config(train,mode,arch,seed)
    resume=folder/'checkpoint.pt'
    steps=STEPS
    if not resume.exists() and (source/'checkpoint.pt').exists():
        shutil.copy2(source/'checkpoint.pt',resume)
        for step,p in steps_at(source).items():
            dest=folder/'checkpoints'/p.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(p,dest)
    start_step=0
    initial=folder/'checkpoints/step_00000.pt'
    if resume.exists():
        start_step=read_fixed_checkpoint(resume,expected)['step']
    elif not initial.exists():
        torch.manual_seed(seed)
        model=temporal.soft_trial_safe.make_model(arch,expected['n_features'],3,DEVICE)
        temporal.soft_trial_safe._save_checkpoint(initial,
            dict(format='soft_trial_safe_v1',config=expected,step=0,model=model.state_dict(),losses=[]))
        del model
    counts=[]
    evaluate=temporal.evaluate_soft
    def measure(z,*a,**kw):
        counts.append(len(z))
        return evaluate(z,*a,**kw)
    temporal.evaluate_soft=measure
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize(DEVICE)
    clock=time.perf_counter()
    model,config,losses,eligible=temporal.fit(train,steps=10000,seed=seed,device=DEVICE,
        architecture=arch,mode=mode,checkpoint_path=resume,checkpoint_steps=steps)
    torch.cuda.synchronize(DEVICE)
    fit_seconds=time.perf_counter()-clock
    peak=torch.cuda.max_memory_allocated(DEVICE)
    reserved=torch.cuda.max_memory_reserved(DEVICE)
    check_pytorch_config(config,expected,resume)
    assert len(losses)==10000 and np.isfinite(losses).all()
    for split in SPLITS:
        temporal.export(model,data[split],folder/f'{split}_embedding.npz',metadata={'behavior':data[split]['behavior'].numpy()})
    original.write_csv(folder/'training_history.csv',[dict(update=i,train_loss=v) for i,v in enumerate(losses,1)])
    hashes=check_embeddings(folder,data)
    complete=dict(config=config,rat=rat,fold=fold,steps=10000,eligible=eligible,started_at_update=start_step,
        timing_definition='wall through fit, including sampler, CUDA and checkpoint writes; excludes export',
        fit_seconds=fit_seconds if not start_step else None,observed_segment_seconds=fit_seconds,
        peak_gpu_bytes=peak,peak_reserved_gpu_bytes=reserved,
        mean_encoded_windows=float(np.mean(counts)) if len(counts)==10000 else None,
        mean_candidate_slots=float(np.mean(counts)) if len(counts)==10000 else None,
        embedding_sha256=hashes,checkpoint_sha256={str(s):sha256(p) for s,p in steps_at(folder).items()})
    atomic_json(folder/'FIT.json',complete)


def campaign():
    manifest=read(MANIFEST)
    if manifest['status']!='validated' or any(sha256(ROOT/p)!=digest for p,digest in manifest['core_sha256'].items()):
        raise RuntimeError('Preflight or runner no longer matches')
    schedule=[]
    reuse=manifest['reusable_other_rats']
    cells={(c['rat'],c['seed'],c['mode'],c['architecture'],c['fold']):c for c in manifest['cells']}
    for seed,rat,mode,arch,_,fold in legacy.SCHEDULE:
        key=rat,seed,mode,arch,fold
        if not cells[key]['full']:
            schedule.append(key)
    state=dict(status='running',pid=os.getpid(),existing_other_rats=reuse,new_required=len(schedule),new_completed=0,
        current=None,started=now())
    with FileLock(OUT/'campaign.lock',timeout=0):
        try:
            for key in schedule:
                rat,seed,mode,arch,fold=key
                folder=full_folder(*key,where=OUT/'new_full')
                state.update(current=dict(zip(('rat','seed','mode','architecture','fold'),key)),updated=now())
                atomic_json(STATE,state)
                if (folder/'FIT.json').exists():
                    fit=read(folder/'FIT.json')
                    if fit['steps']!=10000 or any(sha256(steps_at(folder)[int(s)])!=h for s,h in fit['checkpoint_sha256'].items()):
                        raise RuntimeError(f'Invalid completed cell {folder}')
                else:
                    print(f'START {state["new_completed"]+1}/{len(schedule)} {key}',flush=True)
                    command=[sys.executable, '-u', '-m', __spec__.name, 'worker', rat, str(seed), mode, arch, str(fold)]
                    for attempt in range(2):
                        if subprocess.run(command,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).returncode==0:
                            break
                        print(f'Worker exited for {key}; attempting one checkpoint resume',flush=True)
                    else:
                        raise RuntimeError(f'Worker failed twice: {key}')
                state['new_completed']+=1
                print(f'COMPLETE {state["new_completed"]}/{len(schedule)} {key}',flush=True)
                atomic_json(STATE,dict(state,updated=now()))
            state.update(status='complete',current=None)
        except BaseException as error:
            state.update(status='failed',error=repr(error))
            raise
        finally:
            atomic_json(STATE,dict(state,updated=now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('preflight', help='Verify local references and run the short GPU smoke checks')
    actions.add_parser('campaign', help='Train or resume the cells listed in the verified local manifest')
    action = actions.add_parser('worker', help='Run one cell from the campaign manifest')
    action.add_argument('rat')
    action.add_argument('seed', type=int)
    action.add_argument('mode')
    action.add_argument('arch')
    action.add_argument('fold', type=int)
    args = parser.parse_args()

    torch.set_num_threads(2)
    if args.action == 'preflight':
        preflight()
    elif args.action == 'campaign':
        campaign()
    else:
        worker(args.rat, args.seed, args.mode, args.arch, args.fold)


if __name__ == '__main__':
    main()
