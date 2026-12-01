"""Fit the rat full-recording Soft temporal models and render Figure 1D and ED3."""
from __future__ import annotations

import argparse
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


ROOT = sampling.ROOT
PARENT = ROOT/'results/figura_1/fig1d_ext3'
OUT = PARENT/'stime_soft_time_ridotto_full_recording'
PRIOR = ROOT/'results/parameter_optimization/sampling/achilles/transformer_context_10_20_40/full_sampling/campaign_state.json'
RATS = ('achilles','buddy','cicero','gatsby')
SCHEDULE = [(rat, mode, arch) for rat in RATS for mode in ('time_soft','time_behavior_soft')
            for arch in ('cnn','transformer')]
STEPS = 10000
DEVICE = torch.device('cuda:0')


def fit(rat, mode, arch, data, source_path, steps):
    folder = OUT/'fits'/rat/mode/arch/'seed_42'
    folder.mkdir(parents=True, exist_ok=True)
    result = folder/'manifest.json'
    if result.exists():
        saved = json.loads(result.read_text(encoding='utf-8'))
        if saved['steps'] != steps or any(sha256(folder/name) != digest for name,digest in saved['artifacts'].items()):
            raise ValueError(f'Incompatible completed fit: {folder}')
        return saved
    scales = (None if mode=='time_soft' else
              fit_distance_scales(data, SPECS, split='full_recording', source_ids=data['source_id']))
    scale = None if scales is None else scales['scales'][0]['scale']
    sampler = temporal.TimeSoftSampler(data['time_id'], data['trial_id'], time_offset=10, time_sigma=2.)
    generator = torch.Generator().manual_seed(42)
    draw_rng = torch.Generator(device=DEVICE).manual_seed(42042)
    torch.manual_seed(42)
    model = encoder.make_model(arch, data['windows'].shape[-1], 3, DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    gpu = {key:value.to(DEVICE) for key,value in data.items()}
    config = dict(rat=rat, mode=mode, architecture=arch, seed=42, steps=steps, delta=10, sigma=2.,
        batch=512, shared_candidates=512, embedding_temperature=1., metadata_temperature=.5,
        optimizer='Adam', learning_rate=3e-4, dimension=3, context_bins=10, fit_scope='full_recording',
        source_sha256=sha256(source_path), prepared_hash=encoder._data_hash(data, {}),
        runner_sha256=sha256(__file__), sampler_sha256=sha256(sampling.__file__), scales=scales)
    checkpoint = folder/'checkpoint.pt'
    start, elapsed, history = 0, 0., []
    if checkpoint.exists():
        saved = encoder._read_checkpoint(checkpoint)
        if saved['config'] != config:
            raise ValueError(f'Checkpoint incompatible: {checkpoint}')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['generator'])
        draw_rng.set_state(saved['draw_rng'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        start, elapsed, history = saved['step'], saved['elapsed'], saved['history']
    model.train()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize(DEVICE)
    started = time.perf_counter()
    pending = []
    for step in range(start+1, steps+1):
        batch = sampler.sample(512, generator)
        optimizer.zero_grad(set_to_none=True)
        loss, encoded, candidates = sampling.reduced(model, gpu, batch, mode, 10, scale, draw_rng)
        loss.backward()
        optimizer.step()
        pending.append((loss.detach(), encoded, candidates))
        if step%500==0 or step==steps:
            values = torch.stack([v[0] for v in pending]).cpu().tolist()
            if not all(np.isfinite(values)):
                raise FloatingPointError(f'Nonfinite training loss: {folder}')
            elapsed += time.perf_counter()-started
            for value,(_,n,k) in zip(values,pending):
                history.append(dict(update=len(history)+1, sampled_loss=value, encoded=n, candidates=k))
            pending.clear()
            state = dict(format='soft_trial_safe_v1', config=config, model=model.state_dict(),
                optimizer=optimizer.state_dict(), step=step, elapsed=elapsed, history=history,
                generator=generator.get_state(), draw_rng=draw_rng.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            encoder._save_checkpoint(checkpoint, state)
            sampling.original.write_csv(folder/'training_history.csv', history)
            print(f'{rat} {mode} {arch}: {step}/{steps} seconds={elapsed:.1f}',flush=True)
            torch.cuda.synchronize(DEVICE)
            started=time.perf_counter()
    temporal.export(model, data, folder/'embedding_full.npz')
    with np.load(folder/'embedding_full.npz', allow_pickle=False) as output:
        np.testing.assert_array_equal(output['source_id'], data['source_id'].numpy())
        if not np.isfinite(output['embedding_unit']).all():
            raise ValueError('Nonfinite embeddings')
    artifacts={p.name:sha256(p) for p in (checkpoint,folder/'training_history.csv',folder/'embedding_full.npz')}
    record=dict(status='complete', config=config, steps=steps, rows=len(data['source_id']),
        eligible_anchors=len(sampler.eligible), training_seconds=elapsed,
        average_encoded=float(np.mean([r['encoded'] for r in history])), artifacts=artifacts)
    atomic_json(result, record)
    return record


def render(rat, data):
    sys.path.insert(0,str(ROOT/'cebra_replica'))
    import rat_render_figura1_saved as fig1
    import rat_render_extended_data_3_4_20261028 as ext3

    archive = ROOT/'results/user_soft_rat_fullrecording_t1_3conditions_seed42_v1/CAMPAIGN_STATE.json'
    campaign = json.loads(archive.read_text(encoding='utf-8'))
    raw = np.asarray(joblib.load(ROOT/'data/rat_hippocampus'/f'{rat}.jl')['position'],dtype=np.float32)
    source_hash=sha256(ROOT/'data/rat_hippocampus'/f'{rat}.jl')
    specs = [s for s in fig1.source.SOFT_SPECS if s[2][0]=='direction_position']
    behavior_panels, behavior_records = fig1.load_panels(rat,raw,source_hash,specs,campaign)
    if any(r['status']!='verified' for r in behavior_records):
        raise RuntimeError(f'Missing verified behavior-only figure 1D data for {rat}')
    panels=[]
    provenance=[]
    for mode in ('time_behavior_soft','time_soft'):
        for arch,label in (('cnn','CNN'),('transformer','Transformer')):
            folder=OUT/'fits'/rat/mode/arch/'seed_42'
            record=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            path=folder/'embedding_full.npz'
            if sha256(path)!=record['artifacts'][path.name]:
                raise ValueError('Embedding checksum mismatch')
            with np.load(path,allow_pickle=False) as d:
                np.testing.assert_array_equal(d['source_id'],data['source_id'].numpy())
                z=d['embedding_unit'].copy()
            # Match the archived Figure 1D mask, behavior labels, and original plotting style.
            mask=behavior_panels[0]['mask'].copy()
            title=f'Soft {label}\n'+('Time + Position + Direction' if mode=='time_behavior_soft' else 'Time')
            panels.append(dict(title=title,z=z,behavior=raw,mask=mask,dimension=3))
            provenance.append(dict(title=title.replace('\n',' '),fit=folder.relative_to(ROOT).as_posix(),
                                   embedding_sha256=record['artifacts'][path.name],plot_rows=int(mask.sum()),
                                   fit_rows=len(z),config=record['config']))
    panels.extend(behavior_panels)
    provenance.extend(behavior_records)
    name=rat.capitalize()
    one=PARENT/'figure_1d/plot'/name/'FIGURE_1D_SOFT_REDUCED_SAMPLING'
    fig1.draw(panels,rat,'Figure 1D — Soft',one)
    letter=dict(zip(RATS,'abcd'))[rat]
    three=PARENT/'figure_ext3/sampling_ridotto'/letter/name/'ED3_SOFT_REDUCED_SAMPLING'
    ext3.render_ed3(rat,panels,three)
    atomic_json(OUT/'fits'/rat/'figure_provenance.json',dict(rat=rat,fit_scope='full_recording',
        behavior_only_source=archive.relative_to(ROOT).as_posix(),panels=provenance,
        outputs={str(path.relative_to(ROOT)):sha256(path) for stem in (one,three)
                 for path in (stem.with_suffix('.png'),stem.with_suffix('.pdf'))}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(OUT/'campaign.lock',timeout=0):
        state=dict(status='queued' if args.wait else 'running',total=len(SCHEDULE),completed=0,pid=os.getpid(),current=None,updated=now())
        atomic_json(OUT/'campaign_state.json',state)
        try:
            if args.wait:
                while True:
                    prior=json.loads(PRIOR.read_text(encoding='utf-8'))
                    if prior['status']=='complete': break
                    if prior['status']!='running': raise RuntimeError(f'Previous campaign did not complete: {prior}')
                    if not psutil.pid_exists(prior['pid']):
                        raise RuntimeError(f'Previous campaign process ended without completion: {prior}')
                    time.sleep(5)
            state['status']='running'
            for rat in RATS:
                rows,source=load_full_recording(rat)
                data=temporal.prepare_windows({key:getattr(rows,key) for key in ('neural','behavior',*temporal.ROW_FIELDS)})
                if args.preflight:
                    s=temporal.TimeSoftSampler(data['time_id'],data['trial_id'],10,2.)
                    print(f'{rat}: {len(rows.source_id)} rows, {len(s.eligible)} eligible anchors',flush=True)
                    continue
                for mode,arch in [(m,a) for r,m,a in SCHEDULE if r==rat]:
                    state.update(current=dict(rat=rat,mode=mode,architecture=arch),updated=now())
                    atomic_json(OUT/'campaign_state.json',state)
                    fit(rat,mode,arch,data,source,STEPS)
                    state.update(completed=state['completed']+1,updated=now())
                    atomic_json(OUT/'campaign_state.json',state)
                render(rat,data)
                print(f'{rat}: plots ready',flush=True)
            atomic_json(OUT/'campaign_state.json',dict(state,status='preflight_complete' if args.preflight else 'complete',current=None,updated=now()))
        except BaseException as error:
            atomic_json(OUT/'campaign_state.json',dict(state,status='failed',error=repr(error),updated=now()))
            raise


if __name__=='__main__':
    main()
