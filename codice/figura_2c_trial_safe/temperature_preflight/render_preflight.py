"""Export locally analyzed Achilles cells and render the requested comparisons."""
import itertools
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .run_preflight import OUT, load_json
from .analyze_preflight import CACHE, PLOT_DATA, TEMPORAL, BEHAVIOR_ARM
from user_soft.rat_runner import atomic_json

PLOTS=OUT/'plots'
LABEL={'time_soft':'Time','time_behavior_soft':'Hybrid','position':'Position','direction':'Direction',
       'position_direction':'Position + Direction','cnn':'CNN','transformer':'Transformer'}
PALETTE={.25:'#3157a0',.5:'#d57b24',1.:'#267b5b',2.:'#7c4a99'}
GROUP=['protocol','target','architecture','embedding_temperature','metadata_temperature']
OUTCOMES=['median_position_abs_cm','direction_balanced_accuracy']
OUTCOME_LABELS=['Median position error (cm)','Direction balanced accuracy']
TABLES={'loss':'EXACT_LOSS.csv','geometry':'GEOMETRY_DIAGNOSTICS.csv',
        'affinity':'AFFINITY_DIAGNOSTICS.csv','decoding':'DECODING_VALID.csv'}


def exports(records):
    f={key:pd.DataFrame([r for c in records.values() for r in c[key]]) for key in TABLES}
    existing=[]
    for record in records.values():
        evidence=record['evidence']
        if evidence['protocol']!=BEHAVIOR_ARM:
            continue
        path=OUT.parents[2]/evidence['fit_manifest']
        valid=next(r for r in load_json(path.parent/'DECODING.json') if r['split']=='valid')
        assert valid['position_error_unit']=='metres'
        existing.append({**{k:evidence[k] for k in GROUP},'fold':evidence['fold'],'update':evidence['update'],
            'historical_knn36_position_abs_cm':100*valid['position_median_euclidean_error_native_units'],
            'historical_knn36_direction_balanced_accuracy':valid['direction_balanced_accuracy']})
    if existing:
        f['decoding']=f['decoding'].merge(pd.DataFrame(existing),on=GROUP+['fold','update'],how='left',validate='one_to_one')
    for key,name in TABLES.items():
        frame=f[key].sort_values(GROUP+['fold','update','split'])
        frame.to_csv(OUT/name,index=False)
    final=f['decoding'].query('update==10000').drop(columns=['split']).copy()
    keys=GROUP+['fold']
    for key,columns in (
        ('loss',['cross_entropy','h_q','h_p','kl_q_p','kl_q_uniform','kl_p_uniform','uniform_ce','candidate_count']),
        ('geometry',['mean_vector_norm','effective_rank','equal_area_occupancy','angle_deg_median']),
        ('affinity',['spearman_mean','q_mass_top_5','q_mass_top_10','q_mass_top_50','offset_rank_median'])):
        rows=f[key].query('update==10000 and split=="valid"')
        final=final.merge(rows[keys+[c for c in columns if c in rows]],on=keys,validate='one_to_one')
    metrics=final.select_dtypes(include=np.number).columns.difference(['fold','seed','update','embedding_temperature','metadata_temperature'])
    table=final.groupby(GROUP,as_index=False)[list(metrics)].mean()
    coverage=final.groupby(GROUP,as_index=False).agg(n_folds=('fold','nunique'),folds=('fold',lambda x:','.join(map(str,sorted(x)))))
    table=table.merge(coverage,on=GROUP,validate='one_to_one')
    pairing=['protocol','target','architecture','metadata_temperature','fold']
    endpoints=OUTCOMES+['kl_q_p','mean_vector_norm','effective_rank','equal_area_occupancy','q_mass_top_50']
    baseline=final.loc[final.embedding_temperature.eq(1),pairing+endpoints]
    pairs=final.merge(baseline,on=pairing,suffixes=('','_tau1'),validate='many_to_one')
    for endpoint in endpoints:
        pairs[f'{endpoint}_minus_tau1']=pairs[endpoint]-pairs[f'{endpoint}_tau1']
    contrasts=pairs.groupby(GROUP,as_index=False).agg(
        n_paired_folds=('fold','nunique'),
        **{f'{endpoint}_minus_tau1':(f'{endpoint}_minus_tau1','mean') for endpoint in endpoints})
    table=table.merge(contrasts,on=GROUP,validate='one_to_one')
    table.to_csv(OUT/'SUMMARY.csv',index=False)
    return f,final,table


def save(fig,stem):
    for suffix in ('png','pdf'):
        fig.savefig(PLOTS/f'{stem}.{suffix}',dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def legend(fig, axes):
    entries={}
    for ax in np.ravel(axes):
        h,l=ax.get_legend_handles_labels()
        entries.update(zip(l,h))
    if entries:
        fig.legend(entries.values(),entries.keys(),loc='outside lower center',ncols=min(5,len(entries)),frameon=False)


def matched_temporal_rows(frame):
    if frame.empty:
        return frame
    final=frame[frame["update"].eq(10000)]
    count=final.groupby(['target','architecture','fold']).embedding_temperature.nunique()
    fitted=count[count.eq(3)].reset_index()[['target','architecture','fold']]
    if fitted.empty:
        return frame.iloc[0:0]
    return frame.merge(fitted,on=['target','architecture','fold'],validate='many_to_one')


def curve_figures(family,protocol,targets,target_tau=.5):
    family=family[(family.protocol==protocol)&(family.metadata_temperature==target_tau)]
    if protocol==TEMPORAL:
        family=matched_temporal_rows(family)
    for metric,title in [('cross_entropy','Cross-entropy'),('kl_q_p','KL(Q || P)')]:
        fig,axes=plt.subplots(len(targets),4,figsize=(14,3.2*len(targets)),squeeze=False,layout='constrained')
        for row,target in enumerate(targets):
            for col,(arch,split) in enumerate(itertools.product(('cnn','transformer'),('train','valid'))):
                ax=axes[row,col]
                cell=family[(family.target==target)&(family.architecture==arch)&(family.split==split)]
                for tau,part in cell.groupby('embedding_temperature'):
                    p=part.groupby('update')[metric].agg(['mean','min','max']).sort_index()
                    ax.plot(p.index,p['mean'],color=PALETTE[tau],marker='o',label=f'τ = {tau:g}')
                    if part.fold.nunique()>1:
                        ax.fill_between(p.index,p['min'],p['max'],color=PALETTE[tau],alpha=.14)
                if metric=='cross_entropy' and len(cell):
                    uniform=cell.groupby('update').uniform_ce.mean()
                    ax.plot(uniform.index,uniform,color='.5',ls='--',label='Uniform reference')
                ax.set(title=f'{LABEL[target]} / {LABEL[arch]} / {split.upper()}',xlabel='Updates')
                if col==0:
                    ax.set_ylabel(title)
                ax.grid(alpha=.22)
        fig.suptitle(f'{title} | {"Full sampling" if protocol==TEMPORAL else "Observed Behavior"}')
        legend(fig,axes)
        suffix='' if target_tau==.5 else f'_target_tau_{target_tau:g}'
        save(fig,f'{protocol}_{metric}{suffix}')


def final_figures(final,protocol,targets):
    subset=final[final.protocol==protocol]
    if protocol==TEMPORAL:
        subset=matched_temporal_rows(subset)
    for metrics,labels,stem in (
        (OUTCOMES,OUTCOME_LABELS,'decoding_valid'),
        (['mean_vector_norm','effective_rank','angle_deg_median','equal_area_occupancy'],
         ['Mean vector norm','Effective rank','Median angular distance (°)','Equal-area occupancy'],'geometry_valid'),
        (['spearman_mean','q_mass_top_10','q_mass_top_50'],
         ['Spearman rank correlation','Q mass recovered by top 10','Q mass recovered by top 50'],'affinity_valid')):
        fig,axes=plt.subplots(len(metrics),len(targets)*2,figsize=(3*len(targets)*2,2.7*len(metrics)),squeeze=False,layout='constrained')
        for col,(target,arch) in enumerate(itertools.product(targets,('cnn','transformer'))):
            cell=subset[(subset.target==target)&(subset.architecture==arch)]
            for row,(metric,label) in enumerate(zip(metrics,labels)):
                ax=axes[row,col]
                for mt,group in cell.groupby('metadata_temperature'):
                    p=group.groupby('embedding_temperature')[metric].agg(['mean','min','max']).sort_index()
                    style={.1:':',.5:'-',1.:'--'}.get(float(mt),'-')
                    ax.plot(p.index,p['mean'],ls=style,marker='o',label=f'Target τ = {mt:g}')
                    if group.fold.nunique()>1:
                        ax.fill_between(p.index,p['min'],p['max'],alpha=.12)
                        ax.scatter(group.embedding_temperature,group[metric],s=9,alpha=.45,color='#364e68')
                if row==0: ax.set_title(f'{LABEL[target]} / {LABEL[arch]}')
                if col==0: ax.set_ylabel(label)
                if row==len(metrics)-1: ax.set_xlabel('Embedding temperature')
                ax.set_xticks(sorted(subset.embedding_temperature.unique()))
                ax.grid(alpha=.22)
        if protocol==BEHAVIOR_ARM:
            legend(fig,axes)
        save(fig,f'{protocol}_{stem}')


def manifolds(records):
    info=[(stem,r['evidence']) for stem,r in records.items() if r['evidence']['update']==10000]
    for protocol in (BEHAVIOR_ARM,TEMPORAL):
        targets=sorted({x['target'] for _,x in info if x['protocol']==protocol})
        for target,arch in itertools.product(targets,('cnn','transformer')):
            cells=[(name,x) for name,x in info if x['protocol']==protocol and x['target']==target and x['architecture']==arch]
            if not cells: continue
            row_field='fold' if protocol==TEMPORAL else 'metadata_temperature'
            rv=sorted({x[row_field] for _,x in cells})
            tv=sorted({x['embedding_temperature'] for _,x in cells})
            fig=plt.figure(figsize=(3.35*len(tv),3.6*len(rv)+.5))
            axes=fig.subplots(len(rv),len(tv),subplot_kw={'projection':'3d'},squeeze=False)
            fig.subplots_adjust(left=.035,right=.965,top=.89,bottom=.15,wspace=.10,hspace=.28)
            for i,j in itertools.product(range(len(rv)),range(len(tv))):
                axis=axes[i,j]
                match=[name for name,x in cells if x[row_field]==rv[i] and x['embedding_temperature']==tv[j]]
                if not match:
                    axis.set_axis_off()
                    continue
                with np.load(PLOT_DATA/f'{match[0]}.npz',allow_pickle=False) as archive:
                    z,y=archive['embedding'],archive['behavior']
                for direction,cmap in ((0,'cool'),(1,'viridis')):
                    m=y[:,1]==direction
                    axis.scatter(*z[m].T,c=y[m,0],cmap=cmap,vmin=0,vmax=1.6,s=1.4,alpha=.75,depthshade=False)
                axis.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xticks=[-1,0,1],yticks=[-1,0,1],zticks=[-1,0,1])
                axis.set_box_aspect((1,1,1))
                axis.view_init(elev=23,azim=-112)
                axis.tick_params(labelsize=7)
                axis.grid(False)
                label=f'Fold {rv[i]}' if protocol==TEMPORAL else f'Target τ = {rv[i]:g}'
                axis.set_title(f'{label} / Embedding τ = {tv[j]:g}',fontsize=9)
                for pos in ('xaxis','yaxis','zaxis'):
                    getattr(axis,pos).pane.set_alpha(0)
            for x,cmap,direction in ((.165,'cool','Left'),(.565,'viridis','Right')):
                scalar=plt.cm.ScalarMappable(plt.Normalize(0,1.6),cmap=cmap)
                bar=fig.colorbar(scalar,cax=fig.add_axes([x,.07,.27,.014]),orientation='horizontal')
                bar.set_label(f'{direction} position (m)',fontsize=8)
            fig.suptitle(f'Achilles | {LABEL[target]} | {LABEL[arch]} | VALID')
            save(fig,f'{protocol}_{target}_{arch}_manifold')


def validate_export(frames,table,complete):
    loss=frames['loss']
    assert np.allclose(loss.cross_entropy-loss.h_q,loss.kl_q_p,atol=1e-8,rtol=0)
    assert np.allclose(loss.uniform_ce,np.log(loss.candidate_count),atol=1e-8,rtol=0)
    assert np.allclose(loss.uniform_ce-loss.h_q,loss.kl_q_uniform,atol=1e-8,rtol=0)
    assert np.allclose(loss.uniform_ce-loss.h_p,loss.kl_p_uniform,atol=1e-8,rtol=0)
    for name in ('kl_q_p','kl_q_uniform','kl_p_uniform'):
        assert loss[name].min()>-1e-5
    support=loss.groupby(['protocol','target','architecture','metadata_temperature','fold','split']).agg(
        k_min=('candidate_count','min'),k_max=('candidate_count','max'),hq_min=('h_q','min'),hq_max=('h_q','max'))
    assert support.k_min.eq(support.k_max).all()
    assert (support.hq_max-support.hq_min).max()<1e-4
    aff=frames['affinity']
    assert (aff.q_mass_top_5<=aff.q_mass_top_10+1e-6).all()
    assert (aff.q_mass_top_10<=aff.q_mass_top_50+1e-6).all()
    assert (aff.q_mass_top_50<=1+1e-6).all()
    assert (aff.spearman_defined_anchors+aff.spearman_undefined_anchors==aff.n_anchors).all()
    for name,frame in frames.items():
        assert not frame.duplicated(GROUP+['fold','update','split']).any(),name
        assert set(frame.split)<= {'train','valid'}
    if complete:
        temporal=table[table.protocol==TEMPORAL]
        assert len(temporal)==12 and temporal.n_paired_folds.eq(3).all()
        assert len(table[table.protocol==BEHAVIOR_ARM])==54
        d=frames['decoding']
        assert len(d[d.protocol==TEMPORAL])==24*6+12*5
        assert len(d[d.protocol==BEHAVIOR_ARM])==54
    return dict(loss_identities='passed',fixed_target_entropy_and_pool='passed',
        affinity_ranges_and_ties='passed',unique_rows='passed',
        train_valid_only='passed',complete_grid='passed' if complete else 'pending')


def reports(records,frames,table):
    state=load_json(OUT/'TRAINING_STATE.json')
    terminal=[r['evidence'] for r in records.values() if r['evidence']['update']==10000]
    temporal=[x for x in terminal if x['protocol']==TEMPORAL]
    behavior=[x for x in terminal if x['protocol']==BEHAVIOR_ARM]
    fit_count=len([x for x in temporal if x['embedding_temperature']!=1.])
    expected=set(itertools.product(range(3),('time_soft','time_behavior_soft'),('cnn','transformer'),(1.,.5,.25)))
    found={(x['fold'],x['target'],x['architecture'],x['embedding_temperature']) for x in temporal}
    missing=sorted(expected-found)
    count_hist=sum(bool(x.get('historical_curve')) for x in behavior)
    complete=state['status']=='complete' and not missing and len(behavior)==54
    scope='complete' if complete else 'partial'
    validation=validate_export(frames,table,complete)
    archive_delta=frames['loss'].get('archive_max_abs_difference',pd.Series(dtype=float)).dropna()
    historical=[x for x in temporal if x['embedding_temperature']==1.]
    differences=[x[k] for x in historical for k in ('train_archive_cpu_coordinate_max_abs','valid_archive_cpu_coordinate_max_abs') if k in x]
    atomic_json(OUT/'MANIFEST.json',dict(status=scope,rat='achilles',train_only_for_encoders=True,evaluation_splits=['train','valid'],
        test_embeddings_opened=False,test_metrics_used=False,training_state=state,verified_historical_references='REFERENCE_VERIFICATION.json',
        temporal_combinations_expected=36,temporal_combinations_analyzed=len(temporal),new_fits_analyzed=fit_count,
        behavior_observed_combinations_analyzed=len(behavior),behavior_native_intermediate_loss_files=count_hist,
        missing_temporal_configurations=[list(k) for k in missing],checkpoint_evidence=[r['evidence'] for r in records.values()],
        candidate_sampling=dict(behavior='Original 512 random rows with replacement, same fixed seed and draw order as archive',
            temporal='Fixed 512-anchor draw per split/fold through the original TimeSoftSampler; same supports across targets/temperatures'),
        decoder=dict(fit='TRAIN per fold on strict trial interiors',selection='3 grouped inner TRAIN folds, separate k for each endpoint',
            valid='Official outer VALID strict trial interiors',k_values=[1,3,5,9,15,25,36,50]),
        geometry='All exported rows per split, 50,000 fixed-seed non-self pairs, biased covariance and entropy effective rank',
        rank='Average ranks for exact ties; remove undefined Spearman anchors and report their counts. Fractional expected mass at tied top-k boundary.',
        protocol_differences=['Behavior only has fold 0 and batches of 512 sampled with replacement; candidate pools and objectives differ from temporal.',
            'No historical step 0 is available. Temporal step 0 is saved only for the new fits.',
            'Some fixed-batch Behavior loss histories exist without saved intermediate weights.',
            'CPU re-encoding for temporal diagnostics is consistent across temperatures. Numerical agreement to archived GPU exports is recorded.',
            'VALID is the outer comparison split. No automatic choice is made.'],
        validation=validation,outputs={key:len(frame) for key,frame in frames.items()}))
    lines=['# Achilles — Sensibilità alla temperatura','',
        f'Stato **{("completo" if complete else "parziale")}**. Analizzati {len(behavior)}/54 fit Behavior observed e {len(temporal)}/36 fit Time e Hybrid ({fit_count}/24 nuovi).',
        '', '## Confronti e controlli','',
        '- I 12 riferimenti Full a temperatura 1 sono verificati con hash dei checkpoint, configurazione, supporto dei dati e 10.000 aggiornamenti. I nuovi fit usano lo stesso runner, seed e sampler. Il generatore dei batch coincide con il riferimento ai checkpoint verificati.',
        '- Behavior usa lo split storico del fold 0, con 512 righe estratte con rimpiazzo. Time e Hybrid usano tre fold e il batch originale con candidati attorno a +10 bin. Confrontare le temperature entro ciascuna famiglia mantiene fissi target e supporto. I livelli assoluti delle loss tra famiglie hanno significato diverso.',
        '- Il decoder kNN usa il TRAIN per fit e scelta separata di k su gruppi di trial. L’errore di posizione è la mediana dell’errore assoluto in cm. L’accuratezza bilanciata dà uguale peso alle due direzioni. I risultati riportati per il confronto sono sul VALID ufficiale.',
        '- La CE uniforme vale log(K) sul supporto di P. Le KL dalla uniforme si ottengono sottraendo le entropie corrispondenti. Spearman usa ranghi medi per i pareggi. Le righe costanti sono contate e omesse dalla media Spearman.',
        '- La norma media misura la concentrazione direzionale. Il rango effettivo riassume come si distribuisce la varianza fra le tre dimensioni. Occupazione e antipodi aiutano a distinguere una calotta da una curva estesa di dimensione bassa. La griglia di occupazione dipende dall?orientamento. Le statistiche angolari e gli autovalori sono invarianti alla rotazione.',
        '- I tre fold appartengono allo stesso ratto e i TRAIN si sovrappongono. Le differenze entro fold sono descrittive per Achilles e seed 42.',
        '- I checkpoint storici disponibili determinano la copertura. Per Behavior, i checkpoint intermedi mancanti lasciano disponibili soltanto le curve di loss esatta archiviate, quando presenti. Lo step 0 dei nuovi fit è salvato prima del primo aggiornamento.',
        '- Una KL più bassa mostra una corrispondenza migliore al target del batch e va letta insieme a entrambi gli endpoint di decoding e alle misure di geometria.',
        '- Il TEST non è stato usato. I risultati riguardano Achilles.','']
    if len(archive_delta): lines.extend([f'Per Behavior, lo scarto massimo fra diagnostica finale ricalcolata e archiviata è {archive_delta.max():.3g} nats. Tre manifest storici avevano un separatore Windows non escapato. La lettura è stata riparata in memoria e il digest del relativo checkpoint è stato verificato.',''])
    if differences: lines.extend([f'Per Time e Hybrid, la diagnostica usa inferenza CPU a tutte le temperature. Il massimo scarto per coordinata rispetto all’export GPU storico verificato finora è {max(differences):.3g}.',''])
    for family,heading in ((BEHAVIOR_ARM,'Behavior con temperatura target 0,5'),(TEMPORAL,'Time e Hybrid Full')):
        view=table[(table.protocol==family)&(table.metadata_temperature==.5)]
        if view.empty: continue
        lines.extend([f'## {heading}','',
            '| Target | Encoder | τ embedding | Fold | Errore pos. (cm) | Bal. accuracy dir. | KL VALID | Rango eff. VALID |',
            '|---|---|---:|---:|---:|---:|---:|---:|'])
        for r in view.itertuples():
            lines.append(f'| {LABEL[r.target]} | {LABEL[r.architecture]} | {r.embedding_temperature:g} | {r.n_folds} | '
                f'{r.median_position_abs_cm:.2f} | {100*r.direction_balanced_accuracy:.1f}% | {r.kl_q_p:.3f} | {r.effective_rank:.2f} |')
        lines.extend(['','Le righe a tre fold riportano la media dei rispettivi risultati VALID. Le singole misure sono in DECODING_VALID.csv.',''])
    temporal_effects=table[(table.protocol==TEMPORAL)&(table.n_paired_folds==3)&(table.embedding_temperature!=1.)]
    if len(temporal_effects):
        lines.extend(['## Differenze appaiate rispetto a ? = 1','',
            '| Target | Encoder | ? | ? errore pos. (cm) | ? accuracy dir. (punti %) | ? KL VALID | ? rango eff. |',
            '|---|---|---:|---:|---:|---:|---:|'])
        for r in temporal_effects.itertuples():
            lines.append(f'| {LABEL[r.target]} | {LABEL[r.architecture]} | {r.embedding_temperature:g} | '
                f'{r.median_position_abs_cm_minus_tau1:+.2f} | {100*r.direction_balanced_accuracy_minus_tau1:+.2f} | '
                f'{r.kl_q_p_minus_tau1:+.3f} | {r.effective_rank_minus_tau1:+.2f} |')
        lines.extend(['','Le differenze sono medie dei tre confronti entro fold. Valori negativi favoriscono la configurazione per errore e KL. Per l?accuratezza favoriscono la configurazione valori positivi.',''])
    if len(temporal_effects):
        kl=temporal_effects.kl_q_p_minus_tau1<0
        cm=temporal_effects.median_position_abs_cm_minus_tau1<0
        direction=temporal_effects.direction_balanced_accuracy_minus_tau1>0
        lines.extend([f'Nei {len(temporal_effects)} confronti a tre fold, {int(kl.sum())} riducono la KL. Fra questi, '
            f'{int((kl&cm&direction).sum())} migliorano anche entrambi gli endpoint di decoding. '
            f'L?occupazione della sfera aumenta in {int((temporal_effects.equal_area_occupancy_minus_tau1>0).sum())} confronti.',''])
    lines.extend(['Le altre temperature del target Behavior sono in SUMMARY.csv. Le curve mostrano la media dei fold disponibili e l’intervallo minimo–massimo quando ci sono più fold. Nessuna temperatura è stata selezionata.',''])
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    return complete


def main():
    PLOTS.mkdir(exist_ok=True)
    records={p.stem:load_json(p) for p in CACHE.glob('*.json')}
    frames,final,table=exports(records)
    complete=reports(records,frames,table)
    for protocol,targets in [(BEHAVIOR_ARM,('position','direction','position_direction')),(TEMPORAL,('time_soft','time_behavior_soft'))]:
        if (final.protocol==protocol).any():
            for target_tau in sorted(final.loc[final.protocol==protocol,'metadata_temperature'].unique()):
                curve_figures(frames['loss'],protocol,targets,target_tau)
            final_figures(final,protocol,targets)
    manifolds(records)
    print(f'Report and graphs generated (complete={complete}).')


if __name__=='__main__':
    main()
