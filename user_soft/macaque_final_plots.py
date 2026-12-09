"""Render summaries from verified local macacque tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figura_3/campagna_finale'
COLORS={'CEBRA':'#7662a7','Soft CNN':'#376a9b','Soft Transformer':'#bd4a3c'}
DIMS=(3,4,8,16,32)


def save(fig,name):
    for suffix in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{suffix}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def dimension():
    geo=pd.read_csv(OUT/'GEOMETRY_TRAIN.csv')
    scores=pd.read_csv(OUT/'FIGURE_3H_MATCHED_SCORES.csv')
    fig,axes=plt.subplots(1,3,figsize=(11.5,4),layout='constrained')
    for j,(task,field,title) in enumerate((
            ('position','effective_rank','Effective rank · Position'),
            ('position','score','Position'),
            ('direction','score','Direction'))):
        ax=axes[j]
        data=geo if j==0 else scores
        data=data[data.task.eq(task)]
        for model in COLORS:
            med=[]
            for dim in DIMS:
                values=data.loc[data.model.eq(model)&data.dimension.eq(dim),field].to_numpy(float)
                assert len(values)==5,(task,model,dim,len(values))
                med.append(np.median(values))
                ax.scatter(np.full(len(values),dim),values if j==0 else values*100,s=9,color=COLORS[model],alpha=.35)
            ax.plot(DIMS,np.array(med) if j==0 else np.array(med)*100,marker='o',ms=3,
                    color=COLORS[model],label=model)
        ax.set(title=title,xlabel='Embedding dimension',xticks=DIMS)
        ax.spines[['top','right']].set_visible(False)
    axes[0].plot(DIMS,DIMS,color='gray',linestyle=':',lw=1)
    axes[0].set_ylabel('Effective rank (TRAIN)')
    axes[1].set_ylabel('Position R² (%)')
    axes[2].set_ylabel('Direction accuracy (%)')
    handles=[Line2D([0],[0],color=COLORS[m],label=m) for m in COLORS]
    fig.legend(handles=handles,ncols=3,loc='outside lower center',frameon=False)
    save(fig,'DIMENSION_GEOMETRY_DECODING')


def time_comparisons():
    data=pd.read_csv(OUT/'TIME_LAG_SEED_SCORES.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,metric,title in zip(axes,('knn36_position_xy_r2','knn36_direction_balanced_accuracy'),
                               ('Position R²','Direction balanced accuracy')):
        for method,color,offset in (('CEBRA Time','#7662a7',-.06),('Soft Transformer Time Reduced','#bd4a3c',.06)):
            subset=data[data.method.eq(method)&data.lag_ms.isin((10,100))]
            for seed,g in subset.groupby('seed'):
                if len(g)==2:
                    g=g.sort_values('lag_ms')
                    ax.plot(np.array([0,1])+offset,g[metric],color=color,alpha=.3,lw=.8)
                    ax.scatter(np.array([0,1])+offset,g[metric],color=color,s=15)
            med=subset.groupby('lag_ms')[metric].median().reindex([10,100]).to_numpy()
            ax.plot(np.array([0,1])+offset,med,color=color,lw=2,marker='o',label=method)
        ax.set(title=title,xticks=[0,1],xticklabels=['10 ms','100 ms'],xlabel='Time offset')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,'LAG_10_VS_100')
    subset=data[data.method.isin(('Soft Transformer Time Full','Soft Transformer Time Reduced'))&data.lag_ms.eq(100)]
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for i,metric in enumerate(('knn36_position_xy_r2','training_seconds')):
        ax=axes[i]
        for seed,g in subset.groupby('seed'):
            if len(g)==2:
                f=g[g.method.str.endswith('Full')].iloc[0]
                r=g[g.method.str.endswith('Reduced')].iloc[0]
                ax.plot([0,1],[f[metric],r[metric]],color='#8c969d',alpha=.5,lw=1)
                ax.scatter([0,1],[f[metric],r[metric]],color=['#376a9b','#d28427'],s=20)
        ax.set(xticks=[0,1],xticklabels=['Full','Reduced'],
               ylabel='Position R²' if i==0 else 'Training time (s)')
        ax.spines[['top','right']].set_visible(False)
    save(fig,'FULL_REDUCED_QUALITY_TIME')


def loss_curves():
    d=pd.read_csv(OUT/'NATIVE_TRAINING_CURVES.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,case in zip(axes,('cebra_time','sampled')):
        for lag,color in ((10,'#376a9b'),(100,'#bd4a3c')):
            rows=d[d.method.eq(case)&d.lag_ms.eq(lag)]
            for seed,g in rows.groupby('seed'):
                ax.plot(g.step,g.training_loss,color=color,alpha=.25,lw=.6)
            median=rows.groupby('step').training_loss.median()
            ax.plot(median.index,median.values,color=color,lw=1.5,label=f'{lag} ms')
        ax.set(title='CEBRA Time' if case=='cebra_time' else 'Soft Transformer Time Reduced',
               xlabel='Update',ylabel='Native training loss')
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False)
    save(fig,'NATIVE_TRAINING_LOSS')


def main():
    dimension()
    time_comparisons()
    loss_curves()
    print('Summary plots complete',flush=True)


if __name__=='__main__':
    main()
