"""Paired persistent cohomology and circular coordinates on frozen rat TEST embeddings."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
import sys
import json
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'results/stime_condivise_1e_ext4_2d/full_definitiva/followup_rats'
sys.path.insert(0,str(HERE/'_portable'))
DEST=HERE/'topology'
PRIME=47
PRIMARY_SEED=111
BOOT_SEEDS=list(range(112,122))
H2_N=400
PHASE_LANDMARKS=300
MODES={'direction_position':'Position + Direction','time_soft':'Time','time_behavior_soft':'Hybrid'}


def npz_write(dest,**files):
    temporary=dest.with_suffix('.partial.npz')
    np.savez_compressed(temporary,**files)
    temporary.replace(dest)


def prepare():
    from codice.figura_2c_trial_safe.rat_followup_trajectories import entries, RATS, REFERENCES, method_name, SEED, FOLD, file_digest, OUT
    from user_soft.rat_runner import atomic_json
    inputs=DEST/'inputs'
    inputs.mkdir(exist_ok=True)
    records=[]
    sources=[]
    n_by_rat={}
    for rat in RATS:
        official,original,aligned,ids=entries(rat)
        test=aligned['test']
        test_ids=ids['test']
        index={v:i for i,v in enumerate(official['test'].source_id)}
        ix=np.asarray([index[x] for x in test_ids])
        y=official['test'].behavior[ix]
        trials=official['test'].trial_id[ix]
        stamps=official['test'].time_id[ix]
        n_by_rat[rat]=len(ix)
        ordered=[]
        for mode,reference in REFERENCES.items():
            ordered.append((mode,'reference','CEBRA',reference))
            for arch in ('cnn','transformer'):
                for arm in (('Full',) if mode=='direction_position' else ('Full','Reduced')):
                    ordered.append((mode,arch,arm,method_name(mode,arch,arm)))
        for slot,(mode,arch,arm,method) in enumerate(ordered):
            z,labels=test[method]
            assert z.shape==(len(ix),3) and np.array_equal(y,labels),(rat,method)
            norms=np.linalg.norm(z,axis=1)
            assert np.isfinite(z).all() and (norms>0).all(),(rat,method)
            data=inputs/f'{rat}_{slot:02d}.npz'
            npz_write(data,z=z,source_id=test_ids,trial_id=trials,time_id=stamps,behavior=y)
            records.append(dict(path=str(data),rat=rat,mode=mode,architecture=arch,arm=arm,method=method,slot=slot))
            sources.append(dict(rat=rat,mode=mode,architecture=arch,arm=arm,method=method,
                                source=original[method]['test'][3],sha256=original[method]['test'][4],shape=list(z.shape),
                                ordered_source_id_sha256=file_digest(test_ids)))
    n=min(1000,min(n_by_rat.values()))
    manifest=dict(status='running',encoder_fits=0,rat_scope='4 rats',seed=SEED,fold=FOLD,
        split='official held-out TEST, exact intersection from final Figure 2D; strict interior via available baseline validity masks',
        dimension=3,normalization='L2 per row',distance='Euclidean chord distance',coefficient=PRIME,
        max_filtration_distance='unbounded',primary_sample_n=n,h2_n=min(n,H2_N),h2_nested_seed=PRIMARY_SEED,
        primary_subsample_seed=PRIMARY_SEED,repeat_seeds=BOOT_SEEDS,phase_landmarks=min(n,PHASE_LANDMARKS),
        phase_scope='longest H1 class in DREiMac landmarks; exploratory associations',
        n_test_rows=n_by_rat,sources=sources,decoder_provenance=str((OUT/'DECODING_PROVENANCE.json').name),
        package_versions={p:version(p) for p in ('ripser','dreimac','numpy','scipy')},
        null='none. Historical 2C shuffles concern different behavioral configurations, seed and support coverage. No matched null for all temporal arms.')
    previous=DEST/'MANIFEST.json'
    if previous.is_file() and any((DEST/'cache').glob('*.npz')):
        existing=json.loads(previous.read_text(encoding='utf-8'))
        identity=('seed','fold','dimension','coefficient','primary_sample_n','h2_n','h2_nested_seed',
                  'primary_subsample_seed','repeat_seeds','phase_landmarks','sources','package_versions')
        if any(existing.get(k)!=manifest[k] for k in identity):
            raise ValueError('Topology sources or settings changed. Preserve the existing cached run separately.')
    atomic_json(previous,manifest)
    return records,n


def group_oof(theta,behavior,trials):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, r2_score
    from sklearn.model_selection import GroupKFold
    x=np.column_stack([np.cos(theta),np.sin(theta)])
    direction=behavior[:,1:].argmax(1)
    results={}
    for direction_id in (0,1):
        m=direction==direction_id
        y=behavior[m,0]
        if len(np.unique(trials[m]))<3:
            results[f'phase_position_r2_dir_{direction_id}']=np.nan
            continue
        pred=np.empty(len(y))
        for tr,te in GroupKFold(3).split(x[m],groups=trials[m]):
            pred[te]=LinearRegression().fit(x[m][tr],y[tr]).predict(x[m][te])
        results[f'phase_position_r2_dir_{direction_id}']=float(r2_score(y,pred))
    pred=np.full(len(direction),-1)
    if len(np.unique(trials))>=3:
        for tr,te in GroupKFold(3).split(x,groups=trials):
            if len(np.unique(direction[tr]))<2:
                break
            pred[te]=LogisticRegression().fit(x[tr],direction[tr]).predict(x[te])
    results['phase_direction_balanced_accuracy']=float(balanced_accuracy_score(direction,pred)) if (pred>=0).all() else np.nan
    return results


def lead(diagram):
    finite=diagram[np.isfinite(diagram[:,1])]
    if not len(finite):
        return 0.,0.,0.,0.
    ordered=finite[np.argsort(finite[:,1]-finite[:,0])[::-1]]
    b,d=ordered[0]
    runner_up=(ordered[1,1]-ordered[1,0]) if len(ordered)>1 else 0
    return float(b),float(d),float(d-b),float(runner_up)


def compute(task,n):
    from ripser import ripser
    from dreimac import CircularCoords
    from threadpoolctl import threadpool_limits

    path=Path(task['path'])
    result=DEST/'cache'/path.name
    if result.exists():
        return result
    begin=time.monotonic()
    with threadpool_limits(1), np.load(path,allow_pickle=False) as data:
        z=data['z'].astype(np.float64)
        z/=np.linalg.norm(z,axis=1)[:,None]
        primary=np.random.default_rng(PRIMARY_SEED).choice(len(z),n,replace=False)
        h2=primary[:min(n,H2_N)]
        rep=[]
        ph=ripser(z[primary],maxdim=1,coeff=PRIME)['dgms']
        p2=ripser(z[h2],maxdim=2,coeff=PRIME)['dgms'][2]
        for seed in BOOT_SEEDS:
            sample=np.random.default_rng(seed).choice(len(z),n,replace=False)
            diag=ripser(z[sample],maxdim=1,coeff=PRIME)['dgms'][1]
            rep.append(lead(diag))
        phase_status='ok'
        theta=np.full(n,np.nan)
        phase_metrics={}
        _,_,h1,_=lead(ph[1])
        if h1>0:
            try:
                phase=CircularCoords(z[primary],min(n,PHASE_LANDMARKS),prime=PRIME,maxdim=1)
                theta=np.asarray(phase.get_coordinates(cocycle_idx=0,perc=.5),dtype=float)
                if theta.shape!=(n,) or not np.isfinite(theta).all():
                    raise ValueError('Circular coordinate unavailable for some points')
                phase_metrics=group_oof(theta,data['behavior'][primary],data['trial_id'][primary])
            except Exception as error:
                # DREiMac 0.3.2 raises plain Exception for an infeasible standard range.
                if not (isinstance(error,(ValueError,RuntimeError,IndexError)) or
                        str(error).startswith('The cohomology class selected is too short')):
                    raise
                phase_status=f'{type(error).__name__}: {error}'
                theta[:]=np.nan
        else:
            phase_status='No finite H1 class'
        npz_write(result,diagram_h0=ph[0],diagram_h1=ph[1],diagram_h2=p2,h2_source_id=data['source_id'][h2],
                  source_id=data['source_id'][primary],trial_id=data['trial_id'][primary],time_id=data['time_id'][primary],
                  position=data['behavior'][primary,0],direction=data['behavior'][primary,1:].argmax(1),
                  theta_rad=theta,replicates=np.asarray(rep),phase_status=phase_status,
                  phase_keys=np.asarray(list(phase_metrics),dtype=str),
                  phase_values=np.asarray(list(phase_metrics.values()),dtype=float),seconds=time.monotonic()-begin)
    return result


def make_plots(lifetimes,coords,diagrams):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors={'CEBRA':'#7a6bb2','Full':'#2e669a','Reduced':'#c86127'}
    scales=(max(lifetimes.h1_lifetime.max(),lifetimes.h1_repeat_q75.max())*1.05, lifetimes.h2_lifetime.max()*1.05)
    for rat,frame in lifetimes.groupby('rat',sort=False):
        fig,axes=plt.subplots(2,3,figsize=(11.5,6.1),layout='constrained')
        for col,(mode,title) in enumerate(MODES.items()):
            merits=frame[frame['mode'].eq(mode)]
            for row,field in enumerate(('h1_lifetime','h2_lifetime')):
                ax=axes[row,col]
                for i,m in enumerate(merits.itertuples()):
                    if row==0:
                        ax.plot([m.h1_repeat_q25,m.h1_repeat_q75],[i,i],color=colors[m.arm],alpha=.5,lw=3)
                    ax.scatter(getattr(m,field),i,s=29,color=colors[m.arm],zorder=3)
                labels=['CEBRA' if m.arm=='CEBRA' else f'{"CNN" if m.architecture=="cnn" else "Transformer"} {m.arm}'
                        for m in merits.itertuples()]
                ax.set(yticks=np.arange(len(labels)),yticklabels=labels,xlabel=f'H{row+1} maximum lifetime',xlim=(0,max(.1,scales[row])))
                ax.invert_yaxis()
                ax.grid(axis='x',alpha=.2)
                if row==0: ax.set_title(title)
        fig.suptitle(rat.capitalize())
        for ext in ('png','pdf'):
            fig.savefig(DEST/f'PERSISTENCE_{rat.upper()}.{ext}',dpi=150)
        plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
        ref=diagrams[(diagrams.rat==rat)&(diagrams.arm=='CEBRA')]
        for ax,(mode,title) in zip(axes,MODES.items()):
            data=ref[ref['mode']==mode]
            ax.plot([0,2],[0,2],color='.5',lw=.8)
            for dim,color in ((0,'#777777'),(1,'#117b83'),(2,'#d76e2d')):
                d=data.loc[data.dimension.eq(dim)&np.isfinite(data.death)]
                ax.scatter(d.birth,d.death,s=10,alpha=.72,label=f'H{dim}',color=color)
            ax.set(title=title,xlabel='Birth',xlim=(0,2),ylim=(0,2),aspect='equal')
        axes[0].set_ylabel('Death')
        axes[-1].legend(frameon=False,loc='lower right')
        fig.suptitle(f'{rat.capitalize()} | CEBRA')
        for ext in ('png','pdf'):
            fig.savefig(DEST/f'DIAGRAMS_CEBRA_{rat.upper()}.{ext}',dpi=150)
        plt.close(fig)

        for mode,title in MODES.items():
            part=frame[frame['mode'].eq(mode)]
            fig,axs=plt.subplots(1,len(part),figsize=(3.05*len(part),3.7),
                subplot_kw={'projection':'polar'},squeeze=False,layout='constrained')
            for ax,cell in zip(axs[0],part.itertuples()):
                d=coords[(coords.rat==rat)&(coords.method==cell.method)]
                ax.set_title('CEBRA' if cell.arm=='CEBRA' else f'{"CNN" if cell.architecture=="cnn" else "Transformer"} {cell.arm}',fontsize=10)
                if not d.theta_rad.notna().any():
                    ax.text(.5,.5,'Unavailable',ha='center',va='center',transform=ax.transAxes)
                    ax.set_yticks([])
                    continue
                for direction,cmap in ((0,'viridis'),(1,'cool')):
                    sub=d[d.direction.eq(direction)]
                    ax.scatter(sub.theta_rad,np.full(len(sub),1 if direction==0 else .8),
                        c=sub.position,cmap=cmap,vmin=0,vmax=1.6,s=5,linewidths=0,rasterized=True,alpha=.8)
                ax.set_yticks([])
                ax.set_ylim(0,1.08)
                ax.set_xticks(np.arange(4)*np.pi/2)
            for cmap,label in (('viridis','Right'),('cool','Left')):
                scale=fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0,1.6),cmap=cmap),
                    ax=axs[0].tolist(),orientation='horizontal',shrink=.42,pad=.03,aspect=35)
                scale.set_label(f'{label} position (m)',fontsize=8)
            fig.suptitle(f'{rat.capitalize()} | {title}')
            for ext in ('png','pdf'):
                fig.savefig(DEST/f'PHASE_{rat.upper()}_{mode.upper()}.{ext}',dpi=150)
            plt.close(fig)


def assemble(records):
    from user_soft.rat_runner import atomic_json
    outputs=[]
    diagrams=[]
    coords=[]
    repeats=[]
    points=[]
    for task in records:
        meta={k:v for k,v in task.items() if k not in ('path','slot')}
        with np.load(DEST/'cache'/Path(task['path']).name,allow_pickle=False) as data:
            row=dict(meta,primary_n=len(data['source_id']),h2_n=len(data['h2_source_id']),
                elapsed_seconds=float(data['seconds']),phase_status=str(data['phase_status']))
            for dim in range(3):
                diagram=data[f'diagram_h{dim}']
                b,d,l,second=lead(diagram)
                row.update({f'h{dim}_birth':b,f'h{dim}_death':d,f'h{dim}_lifetime':l,
                            f'h{dim}_runner_up_lifetime':second,f'h{dim}_finite_classes':int(np.isfinite(diagram[:,1]).sum())})
                diagrams.extend(dict(meta,dimension=dim,birth=float(b),death=float(d)) for b,d in diagram)
            rep=data['replicates']
            q1,med,q3=np.quantile(rep[:,2],[.25,.5,.75])
            row.update(h1_repeat_q25=q1,h1_repeat_median=med,h1_repeat_q75=q3)
            row.update({str(k):float(v) for k,v in zip(data['phase_keys'],data['phase_values'])})
            outputs.append(row)
            repeats.extend(dict(meta,subsample_seed=seed,h1_birth=b,h1_death=d,h1_lifetime=l,h1_runner_up_lifetime=s)
                           for seed,(b,d,l,s) in zip(BOOT_SEEDS,rep))
            coords.extend(dict(meta,source_id=int(s),trial_id=int(t),time_id=int(ti),position=float(p),direction=int(dr),theta_rad=float(th))
                for s,t,ti,p,dr,th in zip(data['source_id'],data['trial_id'],data['time_id'],data['position'],data['direction'],data['theta_rad']))
            if meta['arm']=='CEBRA' and meta['mode']=='time_soft':
                h2=set(data['h2_source_id'])
                points.extend(dict(rat=meta['rat'],source_id=int(i),used_for_h2=i in h2) for i in data['source_id'])
    summary,phase,diagram=(pd.DataFrame(x) for x in (outputs,coords,diagrams))
    assert len(summary)==52 and len(repeats)==520
    assert phase.groupby(['rat','source_id']).size().eq(13).all()
    for name,frame in [('PERSISTENCE_SUMMARY',summary),('DIAGRAMS',diagram),('CIRCULAR_COORDINATES',phase),
                       ('H1_SUBSAMPLES',pd.DataFrame(repeats)),('PRIMARY_POINTS',pd.DataFrame(points))]:
        frame.to_csv(DEST/f'{name}.csv',index=False)
    make_plots(summary,phase,diagram)
    from json import loads
    manifest=loads((DEST/'MANIFEST.json').read_text(encoding='utf-8'))
    manifest.update(status='complete',models=len(summary),h1_repeats=len(repeats),
                    coordinates_computed=int(summary.phase_status.eq('ok').sum()))
    atomic_json(DEST/'MANIFEST.json',manifest)


def main():
    DEST.mkdir(exist_ok=True)
    (DEST/'cache').mkdir(exist_ok=True)
    records,n=prepare()
    print(f'{len(records)} models, sample {n}, H2 on nested {min(n,H2_N)}',flush=True)
    with ProcessPoolExecutor(max_workers=3) as executor:
        futures={executor.submit(compute,task,n):task for task in records}
        for i,future in enumerate(as_completed(futures),1):
            task=futures[future]
            future.result()
            print(f'{i}/{len(records)} {task["rat"]} {task["method"]}',flush=True)
    assemble(records)


if __name__=='__main__':
    main()
