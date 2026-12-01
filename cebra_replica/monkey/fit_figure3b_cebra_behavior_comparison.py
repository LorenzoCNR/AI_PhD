"""Fit Position and Position+Direction CEBRA 4D and plot with existing Direction."""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from cebra import CEBRA

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/figura_3/b/stime/cebra_position_direction'
PLOT=ROOT/'results/figura_3/b/plot'
SOURCE=ROOT/'data/monkey_reaching_preload_smth_40/active_all.jl'
REFERENCE=ROOT/'results/monkey_figure3_paper_v1/stage02_embedding/figure3b_e_active_target_4d/seed_42'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def state(value):
    OUT.mkdir(parents=True,exist_ok=True)
    temp=OUT/'campaign_state.tmp'
    temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    temp.replace(OUT/'campaign_state.json')


def main():
    OUT.mkdir(parents=True,exist_ok=True);PLOT.mkdir(parents=True,exist_ok=True)
    status=dict(status='running',pid=os.getpid(),total=2,completed=0,current=None)
    state(status)
    try:
        data=joblib.load(SOURCE)
        x=np.asarray(data['spikes'],dtype=np.float32)
        position=np.asarray(data['pos'],dtype=np.float32)
        length=int(data['trial_len']);n=int(data['num_trials'])
        direction=np.repeat(np.asarray(data['movement_dir'],dtype=np.int32),length)
        if x.shape!=(n*length,65) or position.shape!=(n*length,2) or length!=600:
            raise ValueError('Unexpected active-trial dataset')
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in cebra environment')
        settings=dict(model_architecture='offset10-model',time_offsets=10,batch_size=512,
                      learning_rate=.0003,temperature=1.,max_iterations=10000,
                      output_dimension=4,distance='cosine',conditional='time_delta',device='cuda:0')
        results={}
        for label in ('position','position_direction'):
            folder=OUT/label/'seed_42';folder.mkdir(parents=True,exist_ok=True)
            status['current']=label;state(status)
            manifest=folder/'manifest.json';embedding=folder/'embedding.npz';checkpoint=folder/'model.pt'
            if manifest.exists():
                record=json.loads(manifest.read_text(encoding='utf-8'))
                if sha(embedding)!=record['embedding_sha256'] or sha(checkpoint)!=record['checkpoint_sha256']:
                    raise ValueError(f'Existing fit integrity check failed: {folder}')
            else:
                random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
                model=CEBRA(**settings,verbose=True)
                args=(position,) if label=='position' else (position,direction)
                started=time.perf_counter();print(f'START {label}',flush=True)
                model.fit(x,*args)
                elapsed=time.perf_counter()-started
                model.save(str(checkpoint))
                z=np.asarray(model.transform(x),dtype=np.float32)
                if z.shape!=(len(x),4) or not np.isfinite(z).all():raise ValueError('Invalid embedding')
                np.savez_compressed(embedding,embedding=z,direction=direction,
                                    trial_id=np.repeat(np.arange(n),length),time_id=np.tile(np.arange(length),n))
                np.save(folder/'training_loss.npy',np.asarray(model.state_dict_['loss'],dtype=np.float32))
                record=dict(status='complete',condition=label,seed=42,config=settings,active_trials=n,
                            source_sha256=sha(SOURCE),embedding_sha256=sha(embedding),checkpoint_sha256=sha(checkpoint),
                            updates=len(model.state_dict_['loss']),training_seconds=elapsed,
                            behavioral_inputs=['position_xy']+(['direction'] if label=='position_direction' else []),
                            description='full active recording; descriptive; not held-out')
                manifest.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
                del model
                torch.cuda.empty_cache()
                print(f'COMPLETE {label} seconds={elapsed:.1f}',flush=True)
            with np.load(embedding,allow_pickle=False) as a:
                np.testing.assert_array_equal(a['direction'],direction)
                results[label]=a['embedding'].copy()
            status['completed']+=1;state(status)
        ref_manifest=json.loads((REFERENCE/'EMBEDDING_PROVENANCE.json').read_text(encoding='utf-8'))
        ref_path=REFERENCE/'all_trials.npz'
        if sha(ref_path)!=ref_manifest['embedding_sha256']:raise ValueError('Direction embedding hash mismatch')
        with np.load(ref_path,allow_pickle=False) as a:
            np.testing.assert_array_equal(a['direction'],direction)
            results['direction']=a['embedding_raw'].copy()
        fig,axes=plt.subplots(1,3,figsize=(14,5))
        colors=plt.cm.hsv(np.arange(8)/8)
        for ax,label,title,coords in zip(axes,('position','direction','position_direction'),
            ('Position','Direction','Position + Direction'),((0,1),(2,0),(0,1))):
            z=results[label].reshape(n,length,4);dirs=direction.reshape(n,length)[:,0]
            for d in range(8):
                curve=z[dirs==d].mean(axis=0);ax.plot(curve[:,coords[0]],curve[:,coords[1]],color=colors[d],lw=2)
            ax.set_title('CEBRA — '+title);ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
        fig.suptitle('Figure 3B — CEBRA');fig.subplots_adjust(left=.04,right=.96,top=.82,bottom=.10,wspace=.22)
        for ext in ('png','pdf'):fig.savefig(PLOT/f'Figure_3b_CEBRA_Position_Direction_Comparison.{ext}',dpi=220)
        plt.close(fig)
        status.update(status='complete',current=None);state(status)
        print('COMPLETE plots',flush=True)
    except BaseException as e:
        status.update(status='failed',error=repr(e));state(status);raise


if __name__=='__main__':main()
