"""Wait for the registered Full queue, then complete figures and diagnostics."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time

import pandas as pd
import psutil
from filelock import FileLock

from .analyze_pairs import KEYS, fit_sources, export
from .run_full_definitiva import OUT, ROOT, STATE, MANIFEST, read, local, sha256, steps_at
from user_soft.rat_runner import atomic_json, now

FINALIZER=OUT/'FINALIZATION_STATUS.json'


def invoke(name):
    subprocess.run([sys.executable, '-u', '-m', f'{__package__}.{name}'],cwd=ROOT,check=True,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def write_report(state,stage='running'):
    campaign=read(MANIFEST)
    lines=['# Ratti — Campagna Full e confronti Full vs Reduced','',
        f'Stato della finalizzazione **{stage}**.',
        f'Fit Full mancanti completati **{state["new_completed"]}/{state["new_required"]}**. '
        f'Riutilizzati 120 Full Achilles, {campaign["reusable_other_rats"]} Full sugli altri ratti, '
        '240 Behavior Full e 480 Reduced Time/Hybrid.','',
        '## Protocollo e comparabilità','',
        '- Full Time e Hybrid usano temperatura embedding 1, temperatura Behavior 0,5, offset 10, σ = 2, latente 3D, 512 ancore, Adam a 3e-4 e 10.000 update. Hybrid miscela Time e Behavior con pesi 0,5. Si usano CNN e Transformer, seed 42–51 e tre fold ufficiali.',
        '- Il preflight ha verificato checkpoint, configurazioni, hash delle finestre e identità dei supporti. I sei smoke test GPU separati sul target Hybrid non entrano nelle statistiche.',
        '- Le coppie Full/Reduced condividono ratto, target, rete, seed e fold. Reduced approssima il denominatore usando un pool condiviso e approssima Q con l’estrazione del positivo temporale e, per Hybrid, la rinormalizzazione del Behavior nel sottoinsieme.',
        '- I fit Behavior Full storici usano il contesto concatenato legacy e sono indicati separatamente. Le baseline CEBRA locali condividono gli split, con temperature e budget specifici per modalità. Il TRAIN delle baseline è ripreso dalle tabelle locali a 10 seed. I punteggi TEST sono ricalcolati dal medesimo decoder sui medesimi source_id. conv-piVAE q(z|x,u) rimane un confronto di consistenza con accesso alle etichette a inferenza.',
        '- Per 1E ed EXT4 uso la regressione lineare sul TRAIN e, tra ratti, la griglia delle medie per posizione e direzione. Salvo le coppie ordinate. Le distribuzioni EXT4 aggregano soltanto i tre fold e mantengono le singole coppie.',
        '- Per 2D ciascun metodo usa lo stesso kNN coseno sul TRAIN. Sul VALID si scelgono separatamente k per errore mediano di posizione e balanced accuracy della direzione. Le metriche finali sono su trial TEST. L’intersezione dei source_id rende il supporto comune entro ratto, seed e fold.',
        '- La diagnostica esatta usa pool fissi e identici fra i bracci. Le curve native del Reduced stimano l’obiettivo campionato e le diagnostiche storiche Reduced usano tre batch, quindi sono archiviate a parte. I checkpoint Reduced intermedi non più conservati restano assenti dalla nuova diagnostica completa.',
        '- I tempi Full nuovi includono scritture checkpoint e si fermano prima dell’export degli embedding. I tempi Reduced misurano gli update attivi. Per i Full storici, quando disponibili, sono riportati i tempi tra i checkpoint a 500 e 10.000. Le definizioni accompagnano i dati e non sono usate per una singola stima di speed-up.',
        '- Gli embedding full-recording 1D, EXT3 e 2B hanno una provenienza separata dai fit a fold usati in 1E, 2D ed EXT4.','',
        '## Disponibilità','',
        '- CAMPAIGN_MANIFEST.json e CAMPAIGN_STATUS.json contengono copertura, configurazioni, preflight e stato live.',
        '- recording_figures conserva la verifica 1D/EXT3 e il confronto 2B delle tre formulazioni. extended_data_2 raccoglie la sensitività di Achilles senza nuovi fit.',
        '- TOPOLOGIA_2E_2G_EXT6.md documenta le fonti e la proposta di post-processing, senza analisi topologica eseguita.',
        '- Nessun fit Reduced, sweep di temperatura, nuovo Behavior o addestramento 2C è stato avviato.','']
    if stage=='complete':
        lines.extend(['## Confronti appaiati verificati',''])
        for name,label in [('DECODING_PAIRED.csv','Decoding TEST'),('CONSISTENCY_INTER_PAIRED.csv','Consistenza inter-ratto TRAIN'),
                           ('CONSISTENCY_INTRA_PAIRED.csv','Consistenza intra-ratto TRAIN'),
                           ('GEOMETRY_PAIRED.csv','Geometria'),('EXACT_LOSS_PAIRED.csv','Loss esatta')]:
            table=pd.read_csv(OUT/name)
            lines.append(f'- {label}, {len(table)} righe in {name}.')
        lines.extend(['','Le tabelle riportano Reduced − Full per ogni coppia. Gli aggregati sono descrittivi e conservano i risultati per ratto, target e rete in SUMMARY.csv.',''])
    temp=OUT/'REPORT.tmp'
    temp.write_text('\n'.join(lines),encoding='utf-8')
    temp.replace(OUT/'REPORT.md')


def finalize_sources():
    src=fit_sources(read(MANIFEST),True)
    options=('Full','Reduced')
    evidence=[]
    archived=[]
    for key,arms in src.items():
        rat,seed,fold,mode,arch=key
        for arm in options:
            entry=arms[arm]
            if not entry:
                continue
            folder=ROOT/entry['folder']
            checkpoint_files=steps_at(folder)
            if not checkpoint_files:
                checkpoint_files={10000:ROOT/entry['checkpoint'] if 'checkpoint' in entry else folder/'checkpoint.pt'}
            item=dict(zip(KEYS,key),arm=arm,folder=entry['folder'],embedding_sha256=entry['embedding_sha256'],
                checkpoints={str(step):dict(path=local(path),sha256=sha256(path)) for step,path in checkpoint_files.items()})
            if (folder/'FIT.json').is_file(): item['config_manifest']=local(folder/'FIT.json')
            elif (folder/'decoding.json').is_file(): item['config_manifest']=local(folder/'decoding.json')
            elif (folder/'EXPORT_CELL_MANIFEST.json').is_file(): item['config_manifest']=local(folder/'EXPORT_CELL_MANIFEST.json')
            else: item['config_manifest']=local(folder/'result.json')
            native=folder/('sampled_training.csv' if arm=='Reduced' else 'training_history.csv')
            if native.is_file(): item['native_loss']=dict(path=local(native),sha256=sha256(native))
            if arm=='Reduced':
                old=folder/'exact_loss.csv'
                if old.is_file():
                    with old.open(newline='',encoding='utf-8-sig') as file:
                        archived.extend(dict(row,**dict(zip(KEYS,key)),source=local(old))
                                        for row in csv.DictReader(file) if row['arm']=='reduced')
            evidence.append(item)
    export(pd.DataFrame(archived),'REDUCED_ARCHIVED_EXACT.csv')
    files={
        '1E':('train',['FIGURE_1E_MATRIX.csv','CONSISTENCY_INTER.csv','CONSISTENCY_INTER_PAIRED.csv'],'analyze_pairs.py'),
        'EXT4':('train',['CONSISTENCY_INTRA.csv','CONSISTENCY_INTER.csv','PLOT_POINTS_INTRA.csv','PLOT_POINTS_INTER.csv'],'analyze_pairs.py'),
        '2D':('test',['DECODING_FINAL.csv','DECODING_PAIRED.csv','DECODING_PROVENANCE.json'],'analyze_pairs.py'),
        'Loss/geometria':('train/valid',['EXACT_LOSS_ALL.csv','DECODING_BY_CHECKPOINT.csv','GEOMETRY_DIAGNOSTICS.csv','AFFINITY_DIAGNOSTICS.csv'],'diagnose_pairs.py')
    }
    figures={key:dict(split=split,script=script,metrics={n:sha256(OUT/n) for n in tables},
        figure_files={local(p):sha256(p) for p in (OUT/'plots').glob('*') if p.name.startswith(
            {'1E':'FIGURE_1E','EXT4':'EXTENDED_DATA_4','2D':'FIGURE_2D','Loss/geometria':('EXACT_LOSS','GEOMETRY')}[key])})
        for key,(split,tables,script) in files.items()}
    figures.update({'1D/EXT3/2B':dict(provenance='recording_figures/PROVENANCE.json',script='consolidate_figures.py'),
                    'EXT2':dict(provenance='extended_data_2/PROVENANCE.json',script='consolidate_figures.py')})
    for n,expected in [('DECODING_PAIRED.csv',480),('CONSISTENCY_INTER_PAIRED.csv',1440),('CONSISTENCY_INTRA_PAIRED.csv',4320),
                       ('GEOMETRY_PAIRED.csv',960),('EXACT_LOSS_PAIRED.csv',960)]:
        actual=len(pd.read_csv(OUT/n))
        if actual!=expected:
            raise ValueError(f'Unexpected pairing coverage for {n}: {actual}/{expected}')
    atomic_json(OUT/'FIGURE_MANIFEST.json',dict(figures=figures,soft_fit_sources=evidence,
        baseline_consistency_source='results/stime_condivise_1e_ext4_2d/seed_extension_10seed/run_001',
        baseline_decoding_sources='DECODING_PROVENANCE.json',campaign='CAMPAIGN_MANIFEST.json',updated=now()))


def main():
    with FileLock(OUT/'finalization.lock',timeout=0):
        while True:
            state=read(STATE)
            if state['status']=='complete':
                break
            if state['status']!='running' or not psutil.pid_exists(state['pid']):
                raise RuntimeError(f'Full training stopped: {state}')
            write_report(state,'Full in corso')
            atomic_json(FINALIZER,dict(status='waiting_for_full',updated=now(),pid=os.getpid()))
            time.sleep(120)
        write_report(state,'post-processing in corso')
        atomic_json(FINALIZER,dict(status='p1',updated=now()))
        invoke('analyze_pairs')
        atomic_json(FINALIZER,dict(status='p2',updated=now()))
        invoke('diagnose_pairs')
        finalize_sources()
        write_report(state,'complete')
        atomic_json(FINALIZER,dict(status='complete',updated=now()))


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        atomic_json(FINALIZER,dict(status='failed',error=repr(error),updated=now()))
        raise
