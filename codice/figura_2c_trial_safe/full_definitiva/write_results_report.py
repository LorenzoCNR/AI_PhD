"""Add the numerical results and interpretation after the final campaign audit."""
from __future__ import annotations

import csv
import json
import math
import statistics
import time

import pandas as pd
import psutil
from filelock import FileLock

from .run_full_definitiva import OUT
TRAIN=OUT/'CAMPAIGN_STATUS.json'
FINALIZATION=OUT/'FINALIZATION_STATUS.json'
STATUS=OUT/'REPORT_STATUS.json'
REPORT=OUT/'REPORT.md'
MARKER='## Risultati numerici e interpretazione'
BASE=['rat','mode','architecture']
DISPLAY={'achilles':'Achille','buddy':'Buddy','cicero':'Cicero','gatsby':'Gatsby',
    'time_soft':'Time','time_behavior_soft':'Hybrid','cnn':'CNN','transformer':'Transformer'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path,content):
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(content,encoding='utf-8')
    temporary.replace(path)


def status(stage,**fields):
    write(STATUS,json.dumps(dict(status=stage,**fields),ensure_ascii=False,indent=2)+'\n')


def number(v,scale=1,sign=False):
    if not math.isfinite(float(v)):
        return '—'
    return f'{v*scale:+.2f}'.replace('.',',') if sign else f'{v*scale:.2f}'.replace('.',',')


def cells(group):
    return [DISPLAY.get(k,k) for k in group]


def table(lines,header,rows):
    lines.extend(['','| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|'])
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    lines.append('')


def folded(frame,keys,metrics):
    grouped=frame.groupby(keys,sort=True)
    data=grouped[metrics].mean()
    return data.loc[grouped.fold.nunique().eq(3)].reset_index()


def paired_stats(group,metric,scale=1):
    delta=group[f'{metric}_reduced_minus_full'].dropna()
    q1,q3=delta.quantile([.25,.75])
    return [number(group[f'{metric}_full'].median(),scale),number(group[f'{metric}_reduced'].median(),scale),
            f'{number(delta.median(),scale,sign=True)} [{number(q1,scale,sign=True)}, {number(q3,scale,sign=True)}]']


def outcome_counts(delta,lower):
    epsilon=1e-8
    better=(delta < -epsilon) if lower else (delta > epsilon)
    worse=(delta > epsilon) if lower else (delta < -epsilon)
    return int(better.sum()),int(worse.sum()),int((~better&~worse).sum())


def decoding_section(lines,data,final):
    rows=[]
    fields=('position_error_cm','direction_bacc')
    dec=folded(data,BASE+['seed'],[f'{m}_{s}' for m in fields for s in ('full','reduced','reduced_minus_full')])
    assert len(dec)==160
    for group,frame in dec.groupby(BASE):
        rows.append(cells(group)+[len(frame)]+paired_stats(frame,fields[0])+paired_stats(frame,fields[1],100))
    lines.extend(['### Figura 2D — Decoding sui trial TEST',
        'Ogni unità riassume i tre fold dello stesso seed. Δ è Reduced − Full e le parentesi contengono il primo e il terzo quartile delle differenze appaiate. Un Δ negativo favorisce Reduced per l’errore di posizione. Un Δ positivo lo favorisce per la direzione.'])
    table(lines,['Ratto','Target','Rete','Seed','Pos. Full (cm)','Pos. Reduced (cm)','Δ cm [Q1, Q3]',
                 'Dir. Full (%)','Dir. Reduced (%)','Δ punti % [Q1, Q3]'],rows)
    pos=outcome_counts(dec.position_error_cm_reduced_minus_full,True)
    direction=outcome_counts(dec.direction_bacc_reduced_minus_full,False)
    lines.append(f'Sui {len(dec)} confronti seed × ratto × configurazione, il Reduced ha errore di posizione più basso in {pos[0]}, più alto in {pos[1]} e invariato in {pos[2]}. Per la direzione l’accuratezza bilanciata sale in {direction[0]}, scende in {direction[1]} e resta invariata in {direction[2]}. Le unità condividono animali e dati e i conteggi sono descrittivi.')
    common=folded(final,['rat','method','seed'],list(fields))
    rows=[]
    for (rat,method),frame in common.groupby(['rat','method']):
        rows.append([DISPLAY.get(rat,rat),method,len(frame),number(frame.position_error_cm.median()),
                     number(frame.direction_bacc.median(),100)])
    lines.extend(['','Mediane per metodo sul supporto comune. PCA è deterministica. I risultati storici riproducono gli encoder congelati con il decoder adottato qui.'])
    table(lines,['Ratto','Metodo','Seed disponibili','Errore mediano (cm)','Balanced accuracy (%)'],rows)


def consistency_section(lines,inter,intra):
    lines.extend(['### Figura 1E ed EXT4 — Consistenza sul TRAIN',
        'Per 1E la cella della matrice riporta la media dei punteggi per coppia ordinata di ratti. In EXT4 si conserva ogni coppia dopo la media sui tre fold e si riporta la mediana. Un Δ positivo indica maggiore consistenza per Reduced.'])
    matrix=inter.groupby(['mode','architecture','rat','peer_rat'])[
        ['value_full','value_reduced','value_reduced_minus_full']].mean()
    table(lines,['Target','Rete','Ratto','Ratto di confronto','Full R² (%)','Reduced R² (%)','Δ punti R²'],
        [cells(group)+[number(row.value_full,100),number(row.value_reduced,100),number(row.value_reduced_minus_full,100,True)]
         for group,row in matrix.iterrows()])
    rows=[]
    for label,frame,peer in [('Inter-ratto',inter,'peer_rat'),('Intra-ratto',intra,'peer_seed')]:
        u=folded(frame,BASE+['seed',peer],['value_full','value_reduced','value_reduced_minus_full'])
        for group,part in u.groupby(BASE):
            rows.append([label]+cells(group)+[len(part)]+paired_stats(part,'value',100))
    table(lines,['Confronto','Ratto','Target','Rete','Coppie','Full R² (%)','Reduced R² (%)','Δ punti R² [Q1, Q3]'],rows)


def diagnostics_section(lines):
    lines.extend(['### Loss esatta, affinità e geometria',
        'Ai 10.000 update, le mediane riportate usano confronti sullo stesso supporto. CE e KL sono in nats. Con Q e pool fissi, la differenza di CE coincide con quella di KL. Per norma, rango e occupazione, una variazione descrive la geometria e da sola non misura la qualità del decoding.'])
    for filename,metrics,heading in [
        ('EXACT_LOSS_PAIRED.csv',[('kl_q_p','KL(Q‖P)',1),('h_p','H(P)',1)],'Ottimizzazione'),
        ('GEOMETRY_PAIRED.csv',[('mean_vector_norm','Norma media',1),('effective_rank','Rango effettivo',1),
            ('equal_area_occupancy','Celle sfera (%)',100),('angle_deg_median','Angolo mediano (°)',1)],'Geometria'),
        ('AFFINITY_PAIRED.csv',[('spearman_mean','Spearman',1),('q_mass_top_50','Massa Q top-50 (%)',100),
            ('offset_rank_median','Rango positivo +10',1)],'Affinità')]:
        frame=pd.read_csv(OUT/filename).query('update==10000')
        rows=[]
        for group,part in frame.groupby(BASE+['split']):
            for metric,label,scale in metrics:
                rows.append(cells(group)+[label]+paired_stats(part,metric,scale))
        lines.extend([f'#### {heading}'])
        table(lines,['Ratto','Target','Rete','Split','Metrica','Full','Reduced','Δ [Q1, Q3]'],rows)
    loss=pd.read_csv(OUT/'EXACT_LOSS_ALL.csv')
    n=loss.groupby(['arm','split','update']).size()
    lines.append('Per ciascun checkpoint, i grafici mostrano soltanto le misure effettivamente disponibili. Le diagnostiche Reduced storiche a tre batch sono nella tabella separata e le curve online campionate rimangono nel rispettivo archivio.')
    table(lines,['Braccio','Split','Update','Misure loss esatta'],[list(k)+[int(v)] for k,v in n.items()])


def efficiency_section(lines):
    f=pd.read_csv(OUT/'EFFICIENCY_PAIRED.csv')
    lines.extend(['### Efficienza computazionale',
        'Il numero di finestre codificate è la media per aggiornamento. I tempi Reduced misurano il segmento attivo. I tempi Full nuovi includono scritture checkpoint. Gli storici Full, quando disponibili, coprono gli update da 500 a 10.000. Le definizioni restano separate e non producono uno speed-up unico. Per VRAM si riporta il picco allocato registrato dal rispettivo runner.'])
    rows=[]
    for group,g in f.groupby(BASE):
        for metric,scale,label in [
            ('encoded_windows',1,'Finestre / update'),('peak_gpu_bytes',1/2**30,'VRAM (GiB)')]:
            ex=g[[f'full_{metric}',f'reduced_{metric}']].dropna()
            rows.append(cells(group)+[label,len(ex),number(ex[f'full_{metric}'].median(),scale),
                                     number(ex[f'reduced_{metric}'].median(),scale)])
    table(lines,['Ratto','Target','Rete','Metrica','Coppie con dati','Full mediano','Reduced mediano'],rows)
    rows=[]
    for group,g in f.groupby(BASE+['full_timing'],dropna=False):
        pairs=g[['full_seconds','reduced_seconds']].dropna()
        rows.append(cells(group[:3])+[group[3] if pd.notna(group[3]) else 'dato Full assente',len(pairs),
                                      number(pairs.full_seconds.median()),number(pairs.reduced_seconds.median())])
    table(lines,['Ratto','Target','Rete','Definizione tempo Full','Coppie con dati','Full (s)','Reduced (s)'],rows)
    lines.append(f"Lo stato finale del generatore del pool coincide in {int(f.final_batch_rng_equal.sum())}/{len(f)} celle. Il limite di potenza durante la campagna è stato portato a 240 W. Le letture di temperatura erano puntuali e i log non forniscono una serie termica comune per ogni fit.")


def report():
    must={'DECODING_PAIRED.csv':480,'CONSISTENCY_INTER_PAIRED.csv':1440,
        'CONSISTENCY_INTRA_PAIRED.csv':4320,'GEOMETRY_PAIRED.csv':960,'EXACT_LOSS_PAIRED.csv':960}
    for path,rows in must.items():
        assert len(pd.read_csv(OUT/path))==rows,path
    lines=[MARKER,'','I confronti riportano sia miglioramenti sia peggioramenti, con fold appaiati per ratto, target, encoder e seed. Gli aggregati sono descrittivi per i quattro ratti.']
    decoding_section(lines,pd.read_csv(OUT/'DECODING_PAIRED.csv'),pd.read_csv(OUT/'DECODING_FINAL.csv'))
    consistency_section(lines,pd.read_csv(OUT/'CONSISTENCY_INTER_PAIRED.csv'),pd.read_csv(OUT/'CONSISTENCY_INTRA_PAIRED.csv'))
    diagnostics_section(lines)
    efficiency_section(lines)
    lines.extend(['','### Altre figure e riproducibilità',
        '- [1D, EXT3 e 2B](recording_figures/PROVENANCE.json), con verifica degli artefatti full-recording e confronto delle tre formulazioni di Achille.',
        '- [EXT2](extended_data_2/README.md), con sensibilità alla temperatura di Achille sul VALID. Behavior ha un fold, Time e Hybrid ne hanno tre.',
        '- [2E–2G ed EXT6](TOPOLOGIA_2E_2G_EXT6.md), ricognizione e fattibilità. Questa campagna non ha eseguito esperimenti topologici.',
        '- [Manifest di figure e checkpoint](FIGURE_MANIFEST.json), [tabella aggregata](SUMMARY.csv) e [grafici](plots/).',''])
    base=REPORT.read_text(encoding='utf-8').split(MARKER,1)[0].rstrip()
    write(REPORT,base+'\n\n'+'\n'.join(lines))


def gate():
    while True:
        train=read(TRAIN)
        final=read(FINALIZATION)
        if train['status']=='complete' and final['status']=='complete':
            status('writing_report')
            report()
            status('complete',report='REPORT.md')
            return
        if train['status']=='failed' or final['status']=='failed':
            raise RuntimeError(f'Campaign or finalization failed: {train.get("error")} {final.get("error")}')
        if train['status']=='running' and not psutil.pid_exists(train['pid']):
            raise RuntimeError('Full campaign process exited without reporting completion')
        status('waiting',completed_full=train['new_completed'],required_full=train['new_required'],
               finalization=final['status'])
        time.sleep(60)


if __name__=='__main__':
    with FileLock(OUT/'numerical_report.lock',timeout=0):
        try:
            gate()
        except Exception as error:
            status('failed',error=repr(error))
            raise
