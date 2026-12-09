"""Audit the saved monkey figure set and consolidate verified ED8f scores."""
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cebra_replica.monkey import render_ed8_20261029 as ed
from cebra_replica.monkey.monkey_matched import ROOT, parse_output_dir, read, relative
from user_soft.data import sha256
from user_soft.rat_runner import atomic_json

FIG = ROOT / "results/figura_3"
MODELS=('CEBRA','Soft CNN','Soft Transformer')
COLORS=('#7662a7','#376a9b','#bd4a3c')


def provenance(path):
    return dict(path=relative(path),sha256=sha256(path))


def build(output_dir):
    jobs,plan=ed.soft_jobs()
    audit=[]
    scores=[]
    for j in jobs:
        folder=ed.soft_job_folder(j)
        path=folder/'manifest.json'
        manifest=read(path)
        assert j==manifest['job'] and manifest['actual_updates']==10000,path
        bad=ed.verify_artifacts(folder,manifest)
        assert not bad,(path,bad)
        audit.append(dict(j,manifest=provenance(path),artifact_count=len(manifest['artifacts'])))
        if j['panel']!='f':
            continue
        p=folder/'score.json'
        d=read(p)
        assert (d['fit_split'],d['score_split'],d['k'],d['distance'])==('train','test',36,'cosine')
        task='position' if 'position' in j['fields'] else 'direction_ap'
        scores.append(dict(task=task,
            model='Soft CNN' if j['architecture']=='cnn' else 'Soft Transformer',dimension=j['dimension'],
            seed=j['seed'],score_percent=d['score_percent'],train_rows=d['train_rows'],test_rows=d['test_rows'],
            **provenance(p)))
    ref=ed.DELIVERY/'ED8_AP_DECODING_SEEDS.csv'
    hashed=read(ed.DELIVERY/'ED8_AP_DECODING_PROVENANCE.json')['score_sha256']
    for row in pd.read_csv(ref).itertuples():
        path=ROOT/row.source_result
        digest=sha256(path)
        assert hashed[f'{row.task}/d{row.dimension}/s{row.seed}']==digest
        rec=read(path)
        assert (rec['split_fit'],rec['split_score'],rec['k'],rec['distance'])==('train','test',36,'cosine')
        assert abs(rec['score']-row.score_percent)<1e-8
        scores.append(dict(task='position' if row.task=='ap_pos' else 'direction_ap',model='CEBRA',
            dimension=row.dimension,seed=row.seed,score_percent=row.score_percent,
            train_rows=rec['n_train_rows'],test_rows=rec['n_test_rows'],path=relative(path),sha256=digest))
    frame=pd.DataFrame(scores)
    assert len(frame)==150 and frame.groupby(['task','model','dimension']).seed.nunique().eq(5).all()
    frame.to_csv(output_dir / 'EXT8F_SCORES.csv',index=False)
    summary=frame.groupby(['task','model','dimension']).score_percent.agg(median='median',
        q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75),n='size')
    summary.to_csv(output_dir / 'EXT8F_SUMMARY.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,task,title,ylabel in zip(axes,('position','direction_ap'),
        ('Position','Direction × condition'),('Position R² (%)','Accuracy (%)')):
        for index,(model,color) in enumerate(zip(MODELS,COLORS)):
            for j,dim in enumerate(ed.DIMENSIONS):
                y=frame.loc[frame.task.eq(task)&frame.model.eq(model)&frame.dimension.eq(dim),'score_percent']
                x=j+(index-1)*.19
                ax.scatter(x+np.linspace(-.04,.04,len(y)),y,facecolors='none',edgecolors=color,s=20,label=model if j==0 else None)
                ax.scatter(x,np.median(y),marker='_',s=110,color='#d78531')
        ax.set(title=title,xticks=range(5),xticklabels=ed.DIMENSIONS,xlabel='Embedding dimension',ylabel=ylabel)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,ncols=3,loc='outside lower center',frameon=False)
    for ext in ('png','pdf'):
        fig.savefig(output_dir / f'EXT8F_CEBRA_SOFT.{ext}',dpi=180)
    plt.close(fig)
    # Validate that the current presentation contains real openable figures for each panel.
    inventory={}
    for panel in 'abcdefghi':
        paths=sorted((FIG/panel/'plot').glob('*.png'))
        valid=[]
        invalid=[]
        for path in paths:
            try:
                with Image.open(path) as image:
                    image.verify()
                valid.append(provenance(path))
            except OSError as error:
                invalid.append(dict(path=relative(path),error=str(error)))
        inventory[panel]=dict(valid_png=valid,invalid_png=invalid)
    historical=FIG/'ext8/storico_2026-10-29'
    ext8={panel:[provenance(x) for x in sorted((historical/'plot'/panel).glob('*'))
                 if x.suffix in ('.png','.pdf')] for panel in 'abcdef'}
    atomic_json(output_dir / 'FIGURE3_INVENTORY.json',dict(figure3=inventory,ext8_archived_files=ext8,
        ed8_soft_plan=provenance(plan),ed8_fit_audit=audit,ed8f_scores=150,
        ed8f_support='Archived decoder scores. CEBRA and Soft differ in boundary-bin masks.',
        ed8f_test_rows_by_method={key:sorted(set(map(int,s.test_rows))) for key,s in frame.groupby('model')},
        generated={x.name:sha256(x) for x in (
            output_dir / name for name in (
                'EXT8F_SCORES.csv', 'EXT8F_SUMMARY.csv', 'EXT8F_CEBRA_SOFT.png', 'EXT8F_CEBRA_SOFT.pdf',
            )
        )}))
    print('Verified',len(audit),'EXT8 Soft fits;',len(frame),'EXT8f scores. Figure 3 panels:',{k:len(v['valid_png']) for k,v in inventory.items()},flush=True)

def main():
    build(parse_output_dir(__doc__))


if __name__ == "__main__":
    main()
