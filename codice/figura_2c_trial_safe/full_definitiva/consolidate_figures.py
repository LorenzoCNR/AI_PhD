"""Consolidate frozen temperature and full-recording figure sources."""
import itertools
from pathlib import Path
import shutil
import sys

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run_full_definitiva import ROOT, OUT, local, read, sha256
from user_soft.rat_runner import atomic_json
from cebra_replica import rat_fig2b_soft_sampling_achilles as fig2b
sys.path.insert(0,str(ROOT/'cebra_replica'))
from cebra_replica import rat_fig1d_ed3_five_reference_and_achilles_soft as fig1d

TEMP=ROOT/'results/parameter_optimization/temperature_preflight'


def temperature():
    dest=OUT/'extended_data_2'
    dest.mkdir(exist_ok=True)
    manifest=read(TEMP/'MANIFEST.json')
    assert manifest['status']=='complete'
    names=('EXACT_LOSS.csv','GEOMETRY_DIAGNOSTICS.csv','AFFINITY_DIAGNOSTICS.csv','DECODING_VALID.csv','SUMMARY.csv')
    provenance={name:dict(source=local(TEMP/name),sha256=sha256(TEMP/name)) for name in names}
    for name in names:
        shutil.copy2(TEMP/name,dest/name)
    loss=pd.read_csv(dest/'EXACT_LOSS.csv')
    behavior_taus=loss.loc[loss.protocol.eq('historical_behavior_fold0'),'metadata_temperature'].unique()
    ignored={f'{tau:g}' for tau in (1.5,) if tau not in behavior_taus}
    for path in (TEMP/'plots').iterdir():
        if path.suffix not in ('.png','.pdf') or path.stem.rsplit('_',1)[-1] in ignored:
            continue
        shutil.copy2(path,dest/path.name)
        provenance[path.name]=dict(source=local(path),sha256=sha256(path))
    metrics=(('h_q','H(Q)'),('h_p','H(P)'),('kl_q_uniform','KL(Q || U)'),('kl_p_uniform','KL(P || U)'))
    for protocol,g in loss[(loss['update']==10000)&(loss.split=='valid')].groupby('protocol'):
        targets=g.target.drop_duplicates().tolist()
        fig,axes=plt.subplots(len(targets),4,figsize=(13,3*len(targets)),layout='constrained',squeeze=False)
        for i,target in enumerate(targets):
            group=g[g.target.eq(target)]
            for ax,(field,label) in zip(axes[i],metrics):
                for (arch,mt),rows in group.groupby(['architecture','metadata_temperature']):
                    values=rows.groupby('embedding_temperature')[field].mean()
                    ax.plot(values.index,values,marker='o',label=f'{arch} / target τ {mt:g}')
                ax.set(title=label,xlabel='Embedding temperature')
                ax.set_xticks(sorted(group.embedding_temperature.unique()))
                ax.grid(alpha=.22)
            axes[i,0].set_ylabel(target.replace('_',' '))
        axes[-1,0].legend(fontsize=7)
        for suffix in ('png','pdf'):
            fig.savefig(dest/f'{protocol}_entropy_uniform.{suffix}',dpi=150)
        plt.close(fig)
    atomic_json(dest/'PROVENANCE.json',dict(rat='achilles',seed=42,behavior_folds=[0],temporal_folds=[0,1,2],
        training_launched=False,files=provenance,original_manifest=local(TEMP/'MANIFEST.json')))
    (dest/'README.md').write_text('# Extended Data 2 — Temperature sensitivity\n\nAchilles, seed 42. Behavior usa il fold 0, Time e Hybrid usano i tre fold ufficiali. Il decoding è sul VALID. I CSV conservano i risultati e i checkpoint effettivamente disponibili. I risultati descrivono questo protocollo e questo ratto.\n',encoding='utf-8')


def recording_figures():
    dest=OUT/'recording_figures'
    dest.mkdir(exist_ok=True)
    from PIL import Image
    base=ROOT/'results/risultati_finali_definitivi/ratti'
    inventory=[]
    for p in sorted(base.rglob('*.png')):
        with Image.open(p) as image:
            image.verify()
        inventory.append(dict(path=local(p),sha256=sha256(p),fit_scope='full recording'))
    assert len(inventory)==15
    historical=read(fig2b.OUT/'PROVENANCE_SOFT_TIME_HYBRID.json')
    for name,digest in historical['figure_sha256'].items():
        assert sha256(fig2b.OUT/name)==digest
    data,_=fig2b.run_time_soft.load_recording('achilles',with_behavior=True)
    raw=data['full']
    ids=np.asarray(raw['source_id'])
    trial=np.asarray(raw['trial_id'])
    stamps=np.asarray(raw['time_id'])
    y=np.asarray(raw['behavior'])
    behavior_source=fig1d.original.source
    campaign=read(behavior_source.SOFT/'CAMPAIGN_STATE.json')
    raw_behavior=np.asarray(joblib.load(ROOT/'data/rat_hippocampus/achilles.jl')['position'],dtype=np.float32)
    assert np.array_equal(y,raw_behavior[ids])
    specs=[s for s in behavior_source.SOFT_SPECS if s[2][0]=='direction_position']
    behavior,behavior_provenance=fig1d.original.load_panels('achilles',raw_behavior,
        sha256(ROOT/'data/rat_hippocampus/achilles.jl'),specs,campaign)
    assert len(behavior)==2 and all(r['status']=='verified' for r in behavior_provenance)
    masks=[np.asarray(b['mask'],dtype=bool)[ids] for b in behavior]
    mask=np.logical_and.reduce(masks)
    fig,axes=plt.subplots(2,3,figsize=(11,7),subplot_kw={'projection':'3d'})
    fig.subplots_adjust(left=.025,right=.975,bottom=.13,top=.9,hspace=.22,wspace=.14)
    temporal_sources=[]
    for row,arch in enumerate(('cnn','transformer')):
        b=next(panel for panel in behavior if arch in panel['title'].casefold())
        zs=[b['z'][ids]]
        for mode,template in [('time_soft','full_{}_seed_42'),('time_behavior_soft','joint_full_{}_seed_42')]:
            folder=ROOT/'results/time_soft/achilles'/template.format(arch)
            z,_,evidence=fig2b.read_soft(folder,False,ids,trial,stamps,y)
            zs.append(z)
            temporal_sources.append(dict(architecture=arch,mode=mode,embedding=local(evidence['path']),
                sha256=evidence['digest'],manifest=local(evidence['manifest'])))
        for ax,z,name in zip(axes[row],zs,('Position + Direction','Time','Hybrid')):
            fig2b.draw(ax,z[mask],y[mask],(0,1,2))
            ax.grid(False)
            ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xticks=(-1,0,1),yticks=(-1,0,1),zticks=(-1,0,1))
            ax.set_box_aspect((1,1,1))
            for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
                axis.pane.set_alpha(0)
            ax.set_title(f'{"CNN" if arch=="cnn" else "Transformer"} / {name}',fontsize=10)
    for x,cmap,label in ((.17,'cool','Left'),(.57,'viridis','Right')):
        cax=fig.add_axes([x,.07,.26,.02])
        fig.colorbar(plt.cm.ScalarMappable(norm=fig2b.NORM,cmap=cmap),cax=cax,orientation='horizontal').set_label(f'{label} position (m)')
    fig.suptitle('Achilles | Soft targets | Full recording',y=.975)
    for suffix in ('png','pdf'):
        fig.savefig(dest/f'FIGURE_2B_SOFT_THREE_TARGETS.{suffix}',dpi=180)
    plt.close(fig)
    atomic_json(dest/'PROVENANCE.json',dict(historical_1d_ext3=inventory,
        historical_2b=local(fig2b.OUT/'PROVENANCE_SOFT_TIME_HYBRID.json'),
        figure_sha256={local(p):sha256(p) for p in dest.glob('FIGURE_2B_SOFT_THREE_TARGETS.*')},
        figure_2b=dict(seed=42,fit_scope='full recording',sampling='Full',plot_rows=int(mask.sum()),
            behavior_sources=behavior_provenance,temporal_sources=temporal_sources)))


if __name__=='__main__':
    temperature()
    recording_figures()
