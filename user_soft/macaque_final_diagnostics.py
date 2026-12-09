"""Frozen-checkpoint Time diagnostics on common TRAIN/VALID candidate pools."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from user_soft.data import assert_disjoint, sha256
from user_soft.loss import evaluate_soft
from user_soft.monkey_data import load_train_validation
from user_soft.macaque_final_timecourse import ROOT, OUT, SEEDS, source_folder
from codice.figura_2c_trial_safe import run_monkey_time_sampling_pilot as soft
from codice.figura_2c_trial_safe import run_monkey_heldout_cebra as ceb
from codice.figura_2c_trial_safe import run_time_soft, soft_trial_safe
from codice.figura_2c_trial_safe.temperature_preflight.analyze_preflight import affinity, entropy


def batch_inputs(data, lag, split):
    sampler = run_time_soft.TimeSoftSampler(data['time_id'], data['trial_id'], lag, 2.)
    rng = torch.Generator().manual_seed(9420 if split == 'train' else 9421)
    candidates, anchors = sampler.sample(512, rng)
    digest = hashlib.sha256(candidates.numpy().astype('<i8').tobytes() +
                            anchors.numpy().astype('<i8').tobytes()).hexdigest()
    return candidates, anchors, digest


def local_spearman(q, p):
    correlations = []
    for qi, pi in zip(q, p):
        ix = qi > 1.e-8
        a = rankdata(qi[ix], method='average')
        b = rankdata(pi[ix], method='average')
        a -= a.mean(); b -= b.mean()
        den = np.linalg.norm(a) * np.linalg.norm(b)
        if den > 0:
            correlations.append(float(np.dot(a, b) / den))
    return (float(np.mean(correlations)) if correlations else None, len(correlations))


def load_model(seed, case, lag, step):
    folder = source_folder(seed, case, lag)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
    name = 'encoder.pt' if case == 'cebra_time' else f'step_{step:05d}.pt'
    path = folder / name
    if not path.exists():
        return None, None
    expected = manifest['artifacts'].get(name)
    if not expected or sha256(path) != expected:
        raise ValueError(f'Checkpoint hash mismatch: {path}')
    if case == 'cebra_time':
        model = ceb.new_encoder().eval()
        state = torch.load(path, map_location='cpu', weights_only=True)
    else:
        model = soft_trial_safe.make_model('transformer', 65, 4, soft.DEVICE).eval()
        state = torch.load(path, map_location='cpu', weights_only=True)['model']
    model.load_state_dict(state)
    return model, path.relative_to(ROOT).as_posix()


def measure(model, data, selection, split, info):
    candidates, anchors, digest = selection
    batch = {key: data[key][candidates] for key in ('time_id', 'trial_id')}
    with torch.inference_mode():
        z = soft_trial_safe._encode(model, data['windows'][candidates].to(soft.DEVICE))
        result = evaluate_soft(z, batch, (), mode='time_soft', time_offset=info['lag_ms'],
            time_sigma=2., temperature=1., anchor_indices=anchors)
        mask = result.candidate_mask & result.valid_rows[:, None]
        count = mask.sum(1)[result.valid_rows]
        assert int(count.min()) == int(count.max()) and int(count.min()) == len(candidates)-1
        ce = result.loss.item()
        hq = entropy(result.Q)[result.valid_rows].mean().item()
        hp = entropy(result.P)[result.valid_rows].mean().item()
        k = int(count[0]); uniform = math.log(k)
        offset = (((batch['time_id'][None, :] - batch['time_id'][anchors, None]) == info['lag_ms']) &
                  (batch['trial_id'][None, :] == batch['trial_id'][anchors, None])).to(mask.device)
        o = offset[mask].cpu().numpy().reshape(len(anchors), -1)
        q = result.Q[mask].cpu().numpy().reshape(len(anchors), -1)
        p = result.P[mask].cpu().numpy().reshape(len(anchors), -1)
        assert np.allclose(q.sum(1), 1, atol=1e-5) and np.allclose(p.sum(1), 1, atol=1e-5)
    common = dict(info, split=split, n_anchors=len(anchors), candidates=k, batch_sha256=digest)
    diagnostics = dict(common, cross_entropy=ce, h_q=hq, h_p=hp, kl_q_p=ce-hq,
        kl_q_uniform=uniform-hq, kl_p_uniform=uniform-hp, uniform_ce=uniform,
        max_p_theoretical=math.exp(2)/(math.exp(2)+k-1),
        max_p_empirical_mean=float(p.max(1).mean()), max_q_mean=float(q.max(1).mean()))
    local, nlocal = local_spearman(q, p)
    relations = dict(common, **affinity(q, p, o), spearman_local_mean=local,
                     spearman_local_defined=nlocal)
    return diagnostics, relations


def main():
    torch.set_num_threads(1)
    rows = load_train_validation(ROOT, 'active')
    assert_disjoint(rows)
    data = {s:soft.prepared(rows[s]) for s in ('train', 'valid')}
    selections = {(s,lag): batch_inputs(data[s], lag, s) for s in data for lag in (10,100)}
    loss=[]; relations=[]; sources=[]
    with threadpool_limits(limits=1):
        for lag in (10,100):
            cases = ('cebra_time','sampled','full') if lag == 100 else ('cebra_time','sampled')
            for case in cases:
                for seed in SEEDS:
                    # Intermediates are evaluated for one declared seed; never invent missing checkpoints.
                    steps = (500,2000,5000,10000) if seed == 42 and case != 'cebra_time' else (10000,)
                    for step in steps:
                        model, path = load_model(seed, case, lag, step)
                        if model is None:
                            sources.append(dict(lag_ms=lag,case=case,seed=seed,step=step,status='missing'))
                            continue
                        info=dict(lag_ms=lag,case=case,seed=seed,step=step,checkpoint=path,
                            objective='posthoc_soft_q_cebra_embedding' if case == 'cebra_time' else 'soft_time_exact')
                        for split in data:
                            a,b=measure(model,data[split],selections[(split,lag)],split,info)
                            loss.append(a);relations.append(b)
                        sources.append(dict(**info,status='verified'))
                    print(f'Diagnostics {case} lag {lag} seed {seed}',flush=True)
    pd.DataFrame(loss).to_csv(OUT/'EXACT_DIAGNOSTICS.csv',index=False)
    pd.DataFrame(relations).to_csv(OUT/'AFFINITY_DIAGNOSTICS.csv',index=False)
    (OUT/'EXACT_DIAGNOSTICS_PROVENANCE.json').write_text(json.dumps(dict(
        batch='512 anchors, TimeSoftSampler union; identical within each lag and split for every model and step',
        note='Different lag has different eligible anchors; CEBRA values are posthoc Soft target diagnostics, not native CEBRA loss.',
        temperature=1.,sigma_bins=2.,split='TRAIN/VALID only',sources=sources),indent=2),encoding='utf-8')
    print('Exact diagnostics complete',len(loss),flush=True)


if __name__ == '__main__':
    main()
