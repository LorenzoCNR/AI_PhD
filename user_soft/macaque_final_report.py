"""Build the macaque audit and provenance index from completed local artifacts."""
import json
from pathlib import Path
import pandas as pd

from user_soft.macaque_final_timecourse import ROOT, OUT


def md_table(frame):
    frame=frame.fillna('—')
    rows=[list(map(str,frame.columns))]+[[str(x) for x in row] for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(['| '+' | '.join(rows[0])+' |','| '+' | '.join(['---']*len(rows[0]))+' |']+
                     ['| '+' | '.join(row)+' |' for row in rows[1:]])


def inventory():
    src=ROOT/'results/figura_3/verifica_e_tracce'
    records=[]
    manifest=json.loads((src/'FIGURE_3H_MANIFEST.json').read_text(encoding='utf-8-sig'))
    for cell in manifest['grid']:
        for model in ('CEBRA','Soft CNN','Soft Transformer'):
            train=cell['train_sources'][model];test=cell['test_sources'][model]
            records.append(dict(campaign='3H_behavior',target=cell['task'],model=model,dimension=cell['dimension'],
                seed=cell['seed'],status='archived_completed',train_embedding=train['path'],
                test_embedding=test['path'],provenance=train['manifest'],
                train_sha256=train['sha256'],test_sha256=test['sha256']))
    manifest=json.loads((src/'EXT8F_MATCHED_MANIFEST.json').read_text(encoding='utf-8-sig'))
    for cell in manifest['grid']:
        for model in ('CEBRA','Soft CNN','Soft Transformer'):
            train=cell['train']['sources'][model];test=cell['test']['sources'][model]
            records.append(dict(campaign='ED8f_behavior',target=cell['task'],model=model,dimension=cell['dim'],
                seed=cell['seed'],status='archived_completed',train_embedding=train['path'],
                test_embedding=test['path'],provenance=train['manifest'],
                train_sha256=train['sha256'],test_sha256=test['sha256']))
    for row in pd.read_csv(OUT/'TIME_EFFICIENCY_BY_SEED.csv').itertuples(index=False):
        records.append(dict(campaign='Time_lag',target=f'Time +{row.lag_ms}ms',model=row.case,dimension=4,
            seed=row.seed,status='new_completed' if row.seed==46 else 'archived_completed',
            provenance=row.manifest,train_embedding='',test_embedding='',train_sha256='',test_sha256=''))
    df=pd.DataFrame(records)
    assert len(df)==400 and len(df[df.status.eq('new_completed')])==5
    df.to_csv(OUT/'FIT_INVENTORY.csv',index=False)
    return df


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    inv=inventory()
    summ=pd.read_csv(OUT/'TIME_LAG_SUMMARY.csv')
    sub=summ[['method','lag_ms','n_seeds','knn36_position_xy_r2_median',
              'knn36_median_euclidean_position_error_cm_median','knn36_direction_balanced_accuracy_median',
              'training_seconds_median']].copy()
    sub.columns=['Metodo','Lag ms','Seed','R² posizione','Position error cm','Balanced accuracy direzione','Training s']
    for c in sub.columns[3:]: sub[c]=sub[c].map(lambda x:f'{x:.3f}')
    behavior=pd.read_csv(OUT/'FIGURE_3H_MATCHED_SUMMARY.csv')
    behavior=behavior[behavior.dimension.isin([4,16])].copy()
    behavior=behavior[['task','model','dimension','median','q25','q75','n']]
    for c in ('median','q25','q75'): behavior[c]=behavior[c].map(lambda x:f'{x:.3f}')
    d=pd.read_csv(OUT/'EXACT_DIAGNOSTICS.csv')
    d=d[(d['split']=='valid')&(d.step==10000)].groupby(['case','lag_ms'],as_index=False).agg(
        CE=('cross_entropy','median'),H_Q=('h_q','median'),H_P=('h_p','median'),
        KL=('kl_q_p','median'),P_max=('max_p_empirical_mean','median'),Q_max=('max_q_mean','median'),
        K=('candidates','first'))
    for c in ('CE','H_Q','H_P','KL'): d[c]=d[c].map(lambda x:f'{x:.3f}')
    for c in ('P_max','Q_max'): d[c]=d[c].map(lambda x:f'{100*x:.3f}%')
    consistency=pd.read_csv(OUT/'TIME_CONSISTENCY_SUMMARY.csv')
    for c in ('mean','std_population','median','D_C'): consistency[c]=consistency[c].map(lambda x:f'{x:.3f}')
    eff=pd.read_csv(OUT/'TIME_EFFICIENCY_BY_SEED.csv')
    eff=eff[(eff.lag_ms==100)&(eff.case.isin(['full','sampled']))].groupby('case',as_index=False).median(numeric_only=True)
    eff=eff[['case','active_seconds','mean_distinct_encoded','gpu_peak_allocated_bytes']]
    eff['gpu_peak_allocated_bytes']=eff['gpu_peak_allocated_bytes']/1024**2
    eff.columns=['Metodo','Training s','Finestre distinte/update','Picco GPU MiB']
    for c in eff.columns[1:]: eff[c]=eff[c].map(lambda x:f'{x:.1f}')
    diagrams={
        'DATASET_ACTIVE_PASSIVE':'Medie delle traiettorie attive e passive sul TRAIN, un esempio di tre unità normalizzate solo per visualizzazione.',
        'MANIFOLDS_DIRECTION_TIME_100MS':'Manifold e posizione osservata: medie per direzione, diverse condizioni di target; rotazioni solo descrittive e documentate.',
        'TRAJECTORIES_TIME_100MS':'Posizione della mano osservata e ricostruita da CEBRA-Time e Soft-Time Full/Reduced; stesso trial TEST, coordinate fisiche originali.',
        'TRAJECTORIES_BEHAVIOR_POSITION':'Traiettorie osservate e ricostruite da CEBRA e Soft addestrati su posizione; stessi trial TEST.',
        'LATENT_SYNC_STATIC':'Stesso trial, mano osservata e traiettorie latenti 4D proiettate sulle prime due coordinate; fotogramma a +200 ms.',
        'FIGURE_3H_COMMON_SUPPORT':'Decoding TEST: posizione, direzione e active/passive al variare della dimensione.',
        'EXT8F_COMMON_SUPPORT':'Target congiunti e decoding sul supporto comune, cinque seed.',
        'DIMENSION_GEOMETRY_DECODING':'Effective rank TRAIN e decoding TEST in funzione della dimensione; posizione e direzione usano encoder con target differenti.',
        'LAG_10_VS_100':'Confronto appaiato TEST fra lag, CEBRA-Time e Soft Transformer Reduced.',
        'FULL_REDUCED_QUALITY_TIME':'Qualità TEST e tempo di training, cinque seed, Soft Transformer 100 ms.',
        'DIRECTION_OVER_TIME':'Decoding della direzione a ogni bin; kNN su TRAIN, TEST disgiunto, nessuna nuova levigatura.',
        'NATIVE_TRAINING_LOSS':'Curve di loss native: CEBRA e Soft su pannelli separati, obiettivi e valori non sono direttamente confrontabili.',
        'TIME_EXACT_TRAIN_VALID':'CE e KL esatte ricalcolate su batch diagnostici fissi a checkpoint disponibili, seed 42, +100 ms.'}
    figure='\n'.join(f'- [{name}.pdf]({name}.pdf) · [PNG]({name}.png): {desc}' for name,desc in diagrams.items())
    body=f'''# Macaque — audit finale e guida ai risultati

Questa cartella raccoglie i risultati necessari per la sezione Macaque della tesi senza sovrascrivere gli esperimenti storici. Ambiente: `cebra`. Il file di sintesi è affiancato dai CSV, dai manifest e dagli script di generazione: i valori riportati sotto non sostituiscono le singole misure per seed.

## Stato operativo e inventario

- Completati **5 fit aggiuntivi**, esclusivamente seed 46, per allineare a cinque seed le configurazioni principali Time: CEBRA 10/100 ms, Soft Transformer Reduced 10/100 ms e Soft Transformer Full 100 ms. Sono tutti a 10.000 aggiornamenti; [COMPLETED.json](seed_46/COMPLETED.json).
- [FIT_INVENTORY.csv](FIT_INVENTORY.csv) elenca {len(inv)} voci di risultati: 225 righe 3H, 150 righe ED8f e 25 configurazioni Time. È un inventario di risultati, non un'affermazione che tutti i 400 encoder siano stati riaddestrati ora.
- I fit storici sono stati riutilizzati. Le cinque nuove stime si trovano sotto `seed_46/`. Le figure e i CSV generati qui non modificano i file storici.
- Le configurazioni quantitative hanno seed 42, 43, 44, 45 e 46. Lo stesso soggetto e lo stesso split vengono riutilizzati: i seed misurano la sensibilità all'inizializzazione, non la variabilità fra soggetti o sessioni.

## Dataset e protocollo

Il dataset usato da CEBRA proviene da registrazioni nell'area 2 della corteccia somatosensoriale primaria del macaco, durante reaching in otto direzioni, attivo o passivo. Fonti: [CEBRA, Nature](https://www.nature.com/articles/s41586-023-06031-6), [studio originale di Chowdhury e colleghi](https://elifesciences.org/articles/48198), [dataset originale](https://doi.org/10.5061/dryad.nk98sf7q7). I file locali preelaborati, hash e split sono documentati in [DATASET_PROVENANCE.json](DATASET_PROVENANCE.json) e [DATASET_SPLITS.csv](DATASET_SPLITS.csv). Verificare le condizioni di licenza della fonte prima di riutilizzare immagini pubblicate; le nuove figure qui sono ricavate dai dati locali, non sono foto dell'animale.

La sessione locale contiene 65 unità, 193 trial attivi e 171 passivi, ciascuno di 600 bin da 1 ms; il movimento è allineato al bin 100. Il segnale neurale è stato levigato con una Gaussiana centrata di deviazione standard 40 ms. La finestra dell'encoder è di 10 bin, con contesto `[-5,+4]` ms: questa grandezza non è il lag del target temporale. Per la popolazione attiva, TRAIN/VALID/TEST contengono 141/26/26 trial e rispettivamente 83.331/15.366/15.366 finestre strettamente interne. Gli split della popolazione `all` hanno una ripartizione distinta: non sostituirli automaticamente agli split `active`.

**Limite importante dei fit comportamentali storici:** i manifest riportano `input_policy=legacy_concat`; alcune finestre *durante il training* possono attraversare la giunzione artificiale fra trial nello stesso split. Il decoding qui riportato usa solo finestre strettamente interne e trial TRAIN/TEST disgiunti: questo evita quelle finestre nella valutazione, ma non cancella il possibile effetto sul training. Non è, di per sé, prova di leakage TRAIN–TEST. I fit Time di questa campagna usano finestre vincolate al trial, con gestione ai bordi tramite clamp; non equiparare le due politiche. Riferimenti: [audit storico](../../../user_soft/AUDIT_ISSUES_AND_FIXES.md), [loader](../../../user_soft/data.py) e [implementazione trial-safe](../../../codice/figura_2c_trial_safe/cebra_trial_safe.py).

## Encoder, target e decoder

CNN Offset10: 32 unità nascoste. Transformer: dimensione interna 64, 4 teste, 2 layer, dropout 0,1. Per i fit Time: embedding 4D normalizzato, batch 512, Adam 3e-4, 10.000 aggiornamenti, temperatura embedding 1. I campioni Time sono separati per trial: `Q` è una Gaussiana centrata a +10 oppure +100 bin, con sigma 2 bin; `P` usa similarità coseno e la loss è `CE(Q,P)`. Il confronto Reduced campiona un positivo da `Q` e un insieme condiviso di riferimento; usa una stima del denominatore e non ha la stessa loss numerica nativa della Full. [Runner Time](../../../codice/figura_2c_trial_safe/run_monkey_time_sampling_pilot.py), [loss](../../../user_soft/loss.py).

Nei fit comportamentali 3H, Position usa la distanza euclidea su X,Y con scala stimata su TRAIN e Direction usa una distanza categorica. Per il pannello Active/Passive, gli encoder sono invece addestrati sulla **posizione X,Y**, usando trial sia attivi sia passivi; solo il decoder valuta la classificazione Active/Passive. Le etichette Active/Passive sono invece parte dei target congiunti ED8f: verificare caso per caso il relativo manifest. Le versioni Soft archiviate usano `soft_v1_stable`, temperatura embedding 1 e temperatura metadati 0,5. Non chiamare ibrido un modello Direction-only. Nella 3B originaria CEBRA-Behavior usa la direzione come etichetta ed è addestrato in 4D; la visualizzazione in due coordinate non è un encoder 2D. La 3B usa l'intera registrazione, non una prestazione held-out.

Per 3H e ED8f si confrontano gli stessi `trial_id/time_id` disponibili tra metodi: encoder congelati, decoder kNN coseno con k=36 adattato su TRAIN, valutazione su TEST disgiunto. Le differenze di architettura e campionamento restano presenti: il confronto non dimostra l'effetto causale della sola loss. Per alcuni confronti Time è disponibile anche Ridge con scelta su VALID: vedere i CSV, senza confondere le metriche dei due decoder.

## Risultati Time: lag e confronto con CEBRA

Mediane di cinque seed sul TEST, decoder kNN36. L'errore è la mediana delle distanze euclidee X,Y, in centimetri. [Risultati per seed](TIME_LAG_SEED_SCORES.csv), [riepilogo con dispersione](TIME_LAG_SUMMARY.csv), [differenze appaiate](TIME_PAIRED_DIFFERENCES.csv).

{md_table(sub)}

Nel Transformer Reduced il passaggio da 10 a 100 ms coincide con un forte miglioramento di R² e balanced accuracy; in CEBRA-Time, invece, il R² mediano è maggiore a 10 ms. Quindi **100 ms non è universalmente migliore**. I risultati riguardano un unico split e i lag già provati: il TEST non deve essere riutilizzato per ottimizzare nuove configurazioni.

## Risultati Behavior: Figura 3H

R² per Position e accuracy ordinaria per Direction e Active/Passive; mediana e quartili dei cinque seed, a dimensioni esemplificative 4 e 16. Gli encoder delle righe Position e Active/Passive sono addestrati su X,Y, rispettivamente sui trial attivi e su quelli attivi + passivi; gli encoder Direction sono addestrati sulla direzione dei trial attivi. Tutte le dimensioni, le balanced accuracy e i valori per seed sono in [FIGURE_3H_MATCHED_SCORES.csv](FIGURE_3H_MATCHED_SCORES.csv) e [FIGURE_3H_MATCHED_SUMMARY.csv](FIGURE_3H_MATCHED_SUMMARY.csv).

{md_table(behavior)}

ED8f, inclusi i due target congiunti e le dimensioni 3/4/8/16/32, è in [EXT8F_MATCHED_SCORES.csv](EXT8F_MATCHED_SCORES.csv) e [EXT8F_MATCHED_SUMMARY.csv](EXT8F_MATCHED_SUMMARY.csv); i supporti e le provenienze sono nel [manifest](../verifica_e_tracce/EXT8F_MATCHED_MANIFEST.json).

## Full vs Reduced: costo e qualità

Mediane dei cinque seed per Soft Transformer, Time +100 ms. Le finestre sono quelle distinte codificate dalla CNN/Transformer per update secondo i log; il numero di candidati dell'obiettivo completo è diverso dal numero codificato nel Reduced. Il picco è `torch.cuda.max_memory_allocated`, non la memoria totale riservata dalla GPU.

{md_table(eff)}

Il Reduced impiega circa il 30% del tempo Full e codifica circa il 21% delle finestre distinte, nei fit registrati. I tempi sono osservati, non una garanzia per altro hardware o carico. Le mediane R² sono vicine, mentre il position error mediano è maggiore per Reduced: non si può concludere equivalenza o superiorità generale con cinque seed. I valori per run sono in [TIME_EFFICIENCY_BY_SEED.csv](TIME_EFFICIENCY_BY_SEED.csv).

## Consistency e geometria

La consistency Time seguendo la procedura dei ratti usa regressione lineare e R² fra embedding dello stesso TRAIN, con cinque seed e 20 coppie ordinate. Le coppie condividono seed e non sono osservazioni indipendenti. `D_C = sqrt(mean((1-C)^2))`; minore indica maggiore consistenza secondo questa definizione. È una valutazione sul TRAIN, non un risultato TEST né una consistency inter-soggetto.

{md_table(consistency)}

Per i target comportamentali: [CONSISTENCY_ORDERED_PAIRS.csv](CONSISTENCY_ORDERED_PAIRS.csv), [CONSISTENCY_SUMMARY.csv](CONSISTENCY_SUMMARY.csv). Per Time: [TIME_CONSISTENCY_ORDERED_PAIRS.csv](TIME_CONSISTENCY_ORDERED_PAIRS.csv), [TIME_GEOMETRY_TRAIN.csv](TIME_GEOMETRY_TRAIN.csv). L'effective rank descrive lo spettro della covarianza degli embedding normalizzati; non misura direttamente l'informazione comportamentale. L'occupazione a celle della sfera è calcolata solo nel caso 3D: non estenderla ai modelli 4D.

## Loss e probabilità

Su batch diagnostici fissi e comuni *all'interno dello stesso lag e split*, il seguente riepilogo è la mediana dei cinque seed a 10.000 update su VALID. La riga CEBRA è una **diagnostica post-hoc rispetto al target Soft**, non la loss nativa con cui CEBRA è stato addestrato. Gli insiemi 10 e 100 ms non sono identici perché cambiano le anchor ammissibili. [EXACT_DIAGNOSTICS.csv](EXACT_DIAGNOSTICS.csv) e [AFFINITY_DIAGNOSTICS.csv](AFFINITY_DIAGNOSTICS.csv) conservano anche i checkpoint disponibili del seed 42 e gli hash dei batch.

{md_table(d)}

Con temperatura 1 e K candidati, il massimo teorico assegnabile a un candidato da `P` coseno normalizzata è `exp(2)/(exp(2)+K-1)`. Con migliaia di candidati, il picco di `P` è molto inferiore al picco circa 20% di `Q`: la rete può comunque imparare un ordine utile senza riuscire a riprodurre completamente il target. CE = H(Q) + KL(Q||P); CE vicine a quelle di un'altra loss o a un altro K non sono direttamente confrontabili. Spearman con gestione dei pareggi, affinità locali, massa recuperata dai primi 5/10/50 e rank dell'offset sono nel CSV delle affinità.

### Controllo shuffle

Le figure storiche sono [Soft Transformer active 32D](../ext8/storico_2026-10-29/e/ED8_E_Soft_TRANSFORMER_active_full_32D.pdf) e [riferimento pubblicato CEBRA](../ext8/storico_2026-10-29/e/ED8_E_Published_CEBRA_Loss_Reference.pdf). Nelle run locali ED8e la variabile viene permutata **per singola riga temporale**; perciò la direzione permutata non rimane costante nel trial. È un controllo utile ma diverso da uno shuffle per trial che preserva la struttura temporale. Il grafico pubblicato è una fonte esterna e non un fit eseguito qui; obiettivi, scale e seed devono restare distinti. Non è stata lanciata una nuova campagna di shuffle.

## Decoding della direzione nel tempo

[DIRECTION_OVER_TIME.pdf](DIRECTION_OVER_TIME.pdf) e [dati per seed](DIRECTION_OVER_TIME_SEEDS.csv): kNN36 addestrato separatamente a ogni istante su 141 trial attivi TRAIN, valutato sugli stessi 26 trial TEST; finestra comune da −95 a +495 ms rispetto all'onset, cinque seed. La linea a 12,5% è il caso uniforme per otto classi, ma il TEST non è perfettamente bilanciato: il CSV contiene anche balanced accuracy. Lo smoothing centrato e il contesto dell'encoder possono incorporare informazioni successive all'istante nominale: la leggibilità prima dell'onset **non dimostra predizione causale**. Le curve storiche e i riferimenti conv-piVAE/lineare sono in [ED8d storico](../ext8/storico_2026-10-29/d/ED8_D_Direction_Decoding_Rest_vs_Soft.pdf), con protocollo da controllare prima di sovrapporre i valori.

## Figure pronte e come leggerle

In tutte le figure di traiettorie nuove il cerchio segna l'inizio dell'intervallo visualizzato, il quadrato la fine e la freccia il verso. Il triangolo, ove riportato, indica il movement onset: non coincide necessariamente con l'inizio dell'intervallo. I colori sono le otto direzioni.

{figure}

Per le figure classiche già esistenti: [3B CEBRA e altri metodi](../b/plot/Figure_3b_CEBRA_and_baselines.pdf), [3B Soft](../b/plot/Figure_3b_Soft.pdf). I grafici delle traiettorie fisiche non sono ruotati per migliorarne l'accordo; nel manifold comparativo invece l'allineamento ortogonale illustrativo usa il comportamento e va dichiarato, [trasformazioni](MANIFOLD_TRANSFORMS.json). Non interpretare tale allineamento come prestazione di decoding.

La visualizzazione dinamica è [MP4](LATENT_SYNC.mp4), [GIF](LATENT_SYNC.gif) e [HTML interattivo](LATENT_SYNC.html); quest'ultimo permette di selezionare il metodo mantenendo il riferimento temporale. Mostra coordinate sperimentali della mano e rappresentazioni latenti sincronizzate, non filmati originali del macaco. Dettagli: [LATENT_SYNC_PROVENANCE.json](LATENT_SYNC_PROVENANCE.json).

## Limiti e cose non ricostruite

1. Solo un soggetto e un singolo split: cinque seed non sono cinque animali. I 26 trial TEST, i bin temporali e le coppie di consistency non sono repliche indipendenti dell'intero esperimento.
2. Esistono differenze nel preprocessing dei bordi, nel sampler e nell'obiettivo fra alcune famiglie storiche; non attribuire le differenze osservate alla sola loss.
3. I fit Behavior storici con `legacy_concat` e lo shuffle per riga hanno i limiti descritti sopra. Un controllo trial-safe o uno shuffle per trial richiederebbe una nuova valutazione e, per la loss di training, nuove stime: non sono stati eseguiti né automaticamente autorizzati da questa analisi.
4. Non sono stati inventati checkpoint iniziali o curve di validation native CEBRA non archiviati. Le diagnostiche Time TRAIN/VALID sono ricalcolate sui checkpoint realmente presenti.
5. Il decoding della velocità era opzionale e non è stato eseguito. Nessun nuovo training 2D, esperimento topologico, MARBLE o griglia aggiuntiva è stato avviato.
6. La visualizzazione del manifold dipende dalle coordinate proiettate e può usare un orientamento scelto con il comportamento; non prova che la geometria originale coincida con lo spazio della mano.

## Riferimenti rapidi per la stesura e riproducibilità

Script: [audit](../../../user_soft/macaque_final_audit.py), [seed 46](../../../user_soft/macaque_final_seed46.py), [consistency](../../../user_soft/macaque_final_consistency.py), [diagnostiche](../../../user_soft/macaque_final_diagnostics.py), [decoding temporale](../../../user_soft/macaque_final_timecourse.py), [geometria Time](../../../user_soft/macaque_final_time_geometry.py), [figure](../../../user_soft/macaque_final_visuals.py), [animazione](../../../user_soft/macaque_final_animation.py), [ulteriori figure](../../../user_soft/macaque_final_more_plots.py). Rigenerare le figure non richiede un nuovo training; i sorgenti storici e i checkpoint devono rimanere ai percorsi indicati nei manifest.

Formulazioni inglesi prudenti:

> In a single held-out macaque split, a 100-ms temporal offset improved the position and direction decoding of the reduced-sampling Soft Transformer relative to its 10-ms counterpart across the five evaluated initializations.

> Reduced sampling substantially lowered the observed training time while retaining a similar median position R²; the position-error comparison and the limited number of seeds prevent an equivalence claim.

> Direction was decodable from representations trained with temporal information alone, although centered neural smoothing and bidirectional input context preclude a causal interpretation of pre-onset decoding.

Riferimenti numerici: [TIME_LAG_SEED_SCORES.csv](TIME_LAG_SEED_SCORES.csv) e [TIME_PAIRED_DIFFERENCES.csv](TIME_PAIRED_DIFFERENCES.csv).
'''
    (OUT/'REPORT_MACAQUE_FINAL.md').write_text(body,encoding='utf-8')
    manifest={'status':'complete_with_documented_limitations','new_fits':5,'new_fits_seed':46,
        'configurations':len(inv),'new_training_after_seed46':False,
        'results':[p.name for p in sorted(OUT.iterdir()) if p.is_file()],
        'source_manifests':['results/figura_3/verifica_e_tracce/FIGURE_3H_MANIFEST.json',
            'results/figura_3/verifica_e_tracce/EXT8F_MATCHED_MANIFEST.json'],
        'limitations':['legacy_concat behavioral training','ED8e row-level shuffle',
            'one subject and one held-out split','centered smoothing not causal','optional velocity not run']}
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Audit complete',OUT/'REPORT_MACAQUE_FINAL.md',flush=True)


if __name__=='__main__':
    main()
