"""Verify Figure 3 and Extended Data 8 deliverables and write a local report."""

import json

import pandas as pd
from PIL import Image

from cebra_replica.monkey.monkey_matched import MODELS, parse_output_dir, read
from user_soft.data import sha256


def summarize(output_dir):
    a,b=[pd.read_csv(output_dir / n) for n in ('FIGURE_3H_MATCHED_SCORES.csv','EXT8F_MATCHED_SCORES.csv')]
    assert len(a)==225 and len(b)==150
    for frame in (a,b):
        assert not frame.duplicated(['task','model','dimension','seed']).any()
        assert frame.groupby(['task','dimension','seed']).model.nunique().eq(3).all()
        assert frame.groupby(['task','dimension','seed']).test_rows.nunique().eq(1).all()
    for n in ('FIGURE_3I_POINTS.csv','FIGURE_3I_TIME_100MS_POINTS.csv'):
        f=pd.read_csv(output_dir / n)
        assert len(f)==3*15366 and f.groupby(['trial_id','time_ms']).model.nunique().eq(3).all()
        assert not f.duplicated(['trial_id','time_ms','model']).any()
    inventory=read(output_dir / 'FIGURE3_INVENTORY.json')
    assert len(inventory['ed8_fit_audit'])==136 and all(v['valid_png'] for v in inventory['figure3'].values())
    assert all(inventory['ext8_archived_files'].values())
    assert read(output_dir / 'FIGURE_3H_MANIFEST.json')['status']==read(output_dir / 'EXT8F_MATCHED_MANIFEST.json')['status']=='complete'
    notes=['# Scimmia — copertura Figura 3 ed Extended Data 8','',
        'Verificati PNG utilizzabili per tutti i pannelli 3A–3I e tavole archiviate per EXT8a–f. I nuovi risultati riusano gli encoder congelati. I file precedenti sono conservati.','',
        '## Copertura','',
        '| Pannello | Risultato verificato |','|---|---|',
        '| 3A | Movimenti attivi e passivi osservati. |',
        '| 3B | Metodi di riferimento e Soft. Il confronto visivo locale usa trial attivi full-recording. I modelli CEBRA e Soft mostrati nella 3B usano 4D. |',
        '| 3C | Rappresentazioni colorate per coordinate X,Y. |',
        '| 3D | Rappresentazioni Time. |',
        '| 3E | Rappresentazioni per direzione. |',
        '| 3F–G | Confronti attivo/passivo, con i rispettivi target e le figure CEBRA e Soft CNN/Transformer. |',
        '| 3H | 225 score da 75 CEBRA e 150 Soft su 3 task, 5 dimensioni e 5 seed. Ricalcolati sul supporto comune per ogni confronto. |',
        '| 3I | Due nuove tavole appaiate delle traiettorie X–Y TEST, Behavior 16D e Time 100 ms 4D. |',
        '| EXT8a–e | Figure archiviate verificate. Le curve ufficiali e le repliche Soft hanno obiettivi e protocolli distinti. EXT8d recupera le stime 3H. |',
        '| EXT8f | Completata la tavola Soft e CEBRA. Verificati tutti i 136 fit Soft previsti dal piano EXT8, inclusi i 100 di f. I 150 score di f sono stati ricalcolati su bin comuni. |','',
        'La copertura si riferisce ai metodi e agli output scelti per la tesi. La 3B locale include un solo conv-piVAE. Il notebook ufficiale include altre varianti e autoLFADS.',
        '', '## Figura 3H — supporto e risultati','',
        'Fit dei decoder kNN coseno con k=36 sul TRAIN. TEST su bin identici per i tre metodi, appaiati per trial e time ID. Posizione e direzione usano 15.366 finestre in 26 reach attivi. Attivo/passivo usa 27.186 finestre in 46 trial misti. La metrica di posizione è R² X,Y; direzione e attivo/passivo usano accuracy, con balanced accuracy come diagnostica nel CSV.',
        '', '| Dimensione | Metodo | Posizione R² (%) | Direzione (%) | Attivo/passivo (%) |','|---:|---|---:|---:|---:|']
    for dim in (8,16):
        for model in MODELS:
            z=a[(a.dimension==dim)&a.model.eq(model)].groupby('task').score.median()*100
            notes.append(f'| {dim} | {model} | {z.position:.1f} | {z.direction:.1f} | {z.ap:.1f} |')
    notes.extend(['','## Figura 3I — Behavior e Time','',
        'Si mostrano gli stessi otto reach illustrativi, uno per direzione, scelti prima dello scoring in base alla lunghezza disponibile e all’ID. Il CSV contiene le predizioni di tutti i 26 reach TEST. Nella tavola Behavior 16D si confrontano CEBRA, Soft CNN e Soft Transformer. Nella tavola Time a 100 ms e 4D si confrontano CEBRA CNN e Soft Transformer Full/Reduced. Seed 42 per entrambe le figure.',
        '', '| Time, seed 42 | R² X,Y | Position error (cm) |','|---|---:|---:|'])
    time=read(output_dir / 'FIGURE_3I_TIME_100MS_MANIFEST.json')
    for k,x in time['test_metrics'].items():
        notes.append(f"| {k} | {x['r2_xy']:.3f} | {x['position_error_cm']:.2f} |")
    notes.extend(['','## EXT8f e confronti ancora aperti','',
        'I due esiti dell’EXT8f sono posizione X,Y e la classe congiunta direzione × condizione, a 16 classi, sui trial misti. Il nuovo confronto ha bin TRAIN e TEST appaiati fra CEBRA e Soft. Gli score archiviati con maschere diverse rimangono nel CSV di provenienza.',
        'Il confronto Full/Reduced è già disponibile per Soft-Time a 100 ms, 4D, Transformer, con quattro seed. L’estensione a tutte le dimensioni, agli encoder e ai target di 3H sarebbe una campagna diversa. Una topologia circolare dei reach richiederebbe una domanda distinta rispetto alla pista dei ratti.',
        '', '## File','',
        '- [Figura 3H appaiata](FIGURE_3H_COMMON_SUPPORT.pdf) · [Score](FIGURE_3H_MATCHED_SCORES.csv)',
        '- [Figura 3I Behavior](FIGURE_3I_POSITION_XY_MATCHED.pdf) · [Figura 3I Time](FIGURE_3I_TIME_100MS_MATCHED.pdf)',
        '- [EXT8f appaiata](EXT8F_COMMON_SUPPORT.pdf) · [Score](EXT8F_MATCHED_SCORES.csv)',
        '- [Inventario e hash](FIGURE3_INVENTORY.json) · [Manifest finale](DELIVERABLES.json)',
        '- [Notebook Figura 3](https://cebra.ai/docs/cebra-figures/figures/Figure3.html) · [Notebook EXT8](https://cebra.ai/docs/cebra-figures/figures/ExtendedDataFigure8.html)',''])
    (output_dir / 'REPORT_SCIMMIA.md').write_text('\n'.join(notes),encoding='utf-8')
    outputs={}
    for item in sorted(output_dir.iterdir()):
        if not item.is_file() or item.suffix not in ('.png','.pdf','.csv','.json','.md') or item.name=='DELIVERABLES.json':
            continue
        if item.suffix=='.png':
            with Image.open(item) as im: im.verify()
        if item.suffix=='.pdf':
            assert item.read_bytes().startswith(b'%PDF')
        outputs[item.name]=sha256(item)
    (output_dir / 'DELIVERABLES.json').write_text(json.dumps(dict(status='complete',encoder_fits=0,files=outputs),indent=2)+'\n',encoding='utf-8')
    print(len(outputs), 'files verified')


def main():
    summarize(parse_output_dir(__doc__))


if __name__ == "__main__":
    main()
