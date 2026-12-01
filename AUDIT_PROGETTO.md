# Audit AI_PhD — 1 dicembre 2026

L'audit riguarda codice, campagne, figure e artefatti della replica CEBRA e degli esperimenti Soft sui ratti e sulla scimmia. Lo stato è ricavato da file presenti, conteggi, manifest e tabelle. Le tabelle, i checkpoint e i PDF citati come sorgenti locali si trovano nella copia di lavoro. La [galleria GitHub](results/PAPER_FIGURE_DELIVERY/README.md) contiene i PNG selezionati.

## Dove siamo

- **Ratti:** 1D, Ext3, 1E, 2D ed Ext4 hanno tavole correnti. La 2B di Achille ha il confronto Time e ibrido. La 2C ha più protocolli già eseguiti e resta in pausa per la scelta della tavola finale.
- **Scimmia:** i pannelli 3A–3I hanno output. La 3B ha due tavole definitive per il layout corrente. La 3H ha le metriche standard e i nuovi grafici. Il confronto Soft Time a +100 ms è separato dalla 3H.
- **Ext8f:** i punteggi Soft esistono. Manca il grafico finale aggiornato che li riunisca con CEBRA.

## Tecniche, metodi e campionamento

### Dati, encoder e baseline

| Metodo | Impostazione e uso |
|---|---|
| Dati ratti | CA1, Achille/Buddy/Cicero/Gatsby, bin da 25 ms. Per la parte quantitativa, split per trial con tre fold fissati e seed 42–51. Le tavole 1D/Ext3/2B sono descrittive a registrazione intera. |
| Dati scimmia | Area 2, 65 canali, 1 ms per bin, 600 bin per trial. I bundle attivi, passivi e misti hanno split propri. Le tavole 3B usano 193 trial attivi. Per i risultati held-out si usano i trial del TEST fissato. |
| CNN e Transformer | CNN Offset10 con 32 unità nascoste. Transformer temporale con dimensione interna 64, 4 teste, 2 strati, feed-forward 256, dropout 0,1, codifica posizionale sinusoidale e media temporale prima della proiezione. Ingresso standard di 10 bin (250 ms nei ratti, 10 ms nella scimmia). Uscita Soft normalizzata L2. |
| CEBRA Time / Behavior / ibrido | CNN Offset10, similarità coseno e InfoNCE nei confronti principali. Time usa l'offset temporale. Behavior può usare `time_delta` per dati continui e un campionamento categorico per direzione discreta. L'ibrido combina ramo tempo e ramo comportamento. La 2C include una variante tutta continua, e un controllo CEBRA stock separato. |
| Conv-piVAE | Modello convoluzionale con prior condizionato dal comportamento e likelihood Poisson nel benchmark dei ratti. L'emissione $q(z\mid x)$ legge solo il segnale, $q(z\mid x,u)$ legge anche la label. Nei fit 1E/Ext4: latente 2D, finestra 10 bin, batch richiesto 200, learning rate 2,5e-4 e 1.000 epoche. |
| UMAP / t-SNE / PCA | Nel benchmark quantitativo ratti: 2D. UMAP cosine, 24 vicini, min_dist 0,0001. openTSNE cosine, perplexity 30, init PCA, 1.000 iterazioni. PCA deterministica. I parametri delle tavole a registrazione completa possono differire. |

Nei fit Soft recenti si usano per lo più Adam, learning rate 3e-4 e 10.000 aggiornamenti. Il riferimento locale CEBRA 1E/Ext4 usa 3D, batch 512 e Adam a 3e-4. Behavior e ibrido hanno 10.000 aggiornamenti e temperatura 1. Time ha 4.000 aggiornamenti e temperatura 2,25. Le dimensioni di fit, la temperatura e il budget dei riferimenti vanno verificati pannello per pannello. In 3H la dimensione è una variabile sperimentale: 3, 4, 8, 16, 32.

### Come sono formati i batch Soft

L'obiettivo di riferimento è la cross-entropy fra il target $Q$ e la distribuzione $P$ ottenuta dai coseni degli embedding. Nei rami correnti la temperatura embedding è 1. Nel ramo comportamentale la temperatura delle distanze è 0,5 e la scala è stimata dal supporto del fit.

| Variante | Ancore, positivi e candidati in $P$ |
|---|---|
| Position + Direction completo | Batch di 512 righe con estrazione con rimpiazzo. Il target comportamentale pesa tutte le coppie ammissibili del batch usando la distanza tra vettori `[posizione, destra, sinistra]`. È escluso l'autoabbinamento. Il fit legacy può concatenare i trial agli estremi della finestra. |
| Position + Direction ridotto | Dallo stesso batch iniziale di 512 slot, sceglie 256 ancore e fino a 256 candidati condivisi. $Q_B$ è rinormalizzato sui candidati rimasti. Deduplicazione per slot: due copie dello stesso campione nel batch mantengono possibilità di dropout indipendente. |
| Soft Time completo | 512 ancore con rimpiazzo, ammissibili se esiste il timestamp esatto $t_i+\Delta$ nel medesimo trial. Il pool candidato contiene l'unione delle ancore e dei vicini entro tre sigma dal centro positivo. $Q_T$ pesa i candidati con una gaussiana di sigma 2 bin, esclude l'ancora e vale zero fra trial diversi. In $P$ partecipano gli altri candidati validi dell'unione, inclusi quelli di altri trial. Il fit usa contesti confinati nel trial. |
| Soft Time ridotto | Mantiene le 512 ancore e l'unione candidata costruita dal sampler temporale. Estrae un positivo per ancora da $Q_T$ e fino a 512 candidati casuali condivisi dall'unione, senza rimpiazzo. La rete elabora gli slot distinti. I candidati condivisi approssimano il denominatore di $P$ con correzione `log(K/S)`, dove $K$ è la dimensione dell'unione e $S$ il numero estratto. |
| Soft Time + Position + Direction | Mix $0{,}5Q_T + 0{,}5Q_B$. Nel completo le due affinità si valutano sulla stessa unione. Nel ridotto, la componente temporale usa un positivo estratto e quella comportamentale è normalizzata sul pool condiviso. |
| Soft ibrida CEBRA–SoftCLT, pilota separato | Finestra interna, positivo temporale e 32 vicini neurali. Un positivo comportamentale può venire da fuori dal vicinato. Mix tempo/neurale/comportamento 0,25/0,25/0,50 nel congiunto. Pool di 512 negativi condivisi dal TRAIN. Le configurazioni solo tempo e solo comportamento escludono candidati delle componenti inattive. |

La correzione `log(K/S)` riscalibra la somma campionata prima del log. La loss ridotta resta una stima Monte Carlo e può differire dalla loss calcolata sull'unione completa. **Completo** qui vuol dire tutti i candidati del batch, mentre **registrazione completa** riguarda i dati disponibili per il fit. Sono due proprietà distinte. Sui ratti, +10 bin sono +250 ms. Nella scimmia, +100 bin sono +100 ms e la finestra in ingresso resta di 10 ms. I positivi temporali sono costruiti dai timestamp del trial.

### Decoding, consistenza e controlli

- **2D ratti:** kNN coseno per il decoding sui trial TEST, candidato $k$ scelto sul VALID. $R^2$ calcolato congiuntamente su posizione e due indicatori di direzione. Errore in cm: mediana di $|p-\hat p|$ per split. Per il grafico, media dei tre split per seed e mediana sui seed.
- **1E e Ext4:** regressione lineare fra embedding del TRAIN. Per il confronto tra ratti, si appaiano le medie per posizione e direzione lungo la pista. La 1E riassume ciascuna coppia in una matrice. Ext4 mantiene le distribuzioni fra ratti e fra seed. Lo stesso $R^2$ indica un confronto tra rappresentazioni.
- **3H e piloti scimmia:** kNN coseno con $k=36$ su TRAIN. $R^2$ per XY, accuratezza per direzione e attivo/passivo nella 3H. Nei piloti Time sono disponibili anche accuratezza bilanciata e Ridge, con alpha scelta sul VALID. Gli esperimenti con Time e la 3H usano obiettivi e popolazioni differenti.
- **Controlli:** sono presenti shuffle delle label, shuffle del segnale e confronto della geometria con copertura della sfera, concentrazione, separazione e antipodi. I due shuffle rispondono a domande diverse. Per le loss si confrontano andamento, calo relativo e, dove disponibili, CE, entropia di $Q$ e KL calcolate sugli stessi batch. Il valore assoluto InfoNCE CEBRA ha una scala diversa da Soft CE.

## Ratti — risultati per pannello

| Pannello | Risultato presente | Cosa resta |
|---|---|---|
| 1C | In `results/rat_figure_gap_closure_v1/figure1c/` sono presenti riepilogo dei dati e provenienza del pannello descrittivo. | Il vecchio grafico non è in quel percorso. Rigenerarlo dai dati se serve nella consegna. |
| 1D | Achille, registrazione completa. Tavola con CEBRA Time, CEBRA Position + Direction, conv-piVAE $q(z\mid x)$, t-SNE e UMAP. Tavole Soft completa e ridotta, ciascuna con Time e Position + Direction, CNN e Transformer. | Nessun fit richiesto per il layout corrente. L'ibrido è mostrato in 2B. |
| Ext3 | Quattro ratti, cinque metodi standard ciascuno. Soft ridotta con Time e Position + Direction per entrambe le reti. I tre fit UMAP che mancavano sono conclusi e i relativi grafici esistono. | Nel ramo Soft completo Buddy, Cicero e Gatsby mostrano solo Position + Direction. Per avere anche Time con entrambe le reti servirebbero **6 fit** a registrazione intera. |
| 1E | Due tavole, baseline e Soft. Un solo conv-piVAE $q(z\mid x)$. Consistenza fra ratti sul TRAIN. | La consistenza held-out sarebbe una verifica aggiuntiva. |
| 2B | Achille, seed 42, dati completi. CEBRA e Soft Time/Time + Position + Direction. Soft CNN e Transformer in entrambe le modalità di campionamento. La baseline CEBRA ibrida è 5D e se ne mostrano tre coordinate. | Il pannello corrente copre Time e ibrido. Un riepilogo unico con Position e shuffle secondo il protocollo definitivo richiede di selezionare e riallineare le prove già esistenti. |
| 2C | Confronti delle condizioni reali e shuffle. La campagna a caratteristiche continue su Achille e Gatsby conta 24 fit CEBRA verificati, 20 nuovi e 4 riusati, con Soft salvata. Esiste anche il confronto separato con 12 fit CEBRA stock su Achille e una campagna precedente su quattro ratti. | Decidere quale protocollo entra nella tesi. Verificare sempre trial, decoder, supporto e scala delle loss. I risultati a un seed e un fold sono descrittivi. |
| 2D | Quattro ratti. $R^2$ di decoding posizione + direzione ed errore mediano di posizione in cm sul TEST. Decoder su TRAIN e scelta di $k$ sul VALID. Grafici e tabelle delle mediane già pronti. | Per una tavola aggiuntiva con traiettorie attuali, rigenerare le predizioni dai fit correnti. Le vecchie tavole di traiettorie sono state ritirate. |
| Ext4 | Consistenza sul TRAIN fra ratti e fra run. Quattro pannelli nello stesso stile della 2D. Le tabelle mantengono le mediane per metodo. | Per **Position + Direction** il confronto corrente usa ancora Soft a campionamento completo. Per aggiungere il ridotto a tutta la griglia, il preventivo teorico è **240 fit** (4 ratti × 2 reti × 10 seed × 3 split), da deduplicare prima di un avvio. |

Fonti locali da cui ripartire:

- `results/figura_1/fig1d_ext3/`: tavole separate e manifest delle campagne **16/16** Time/ibrido ridotti e **8/8** Position + Direction ridotti su registrazione completa. Le 16 celle comprendono anche l'ibrido, fuori dalla 1D/Ext3 corrente.
- `results/stime_condivise_1e_ext4_2d/sampling_ridotto/`: **444 fit completati e 36 riutilizzati**, ossia 480 celle di Time e ibrido su quattro ratti, due architetture, 10 seed e 3 split. Time e ibrido nelle figure correnti provengono da questa campagna. Achille ha anche 120 celle a campionamento completo per le stesse condizioni su split.
- `results/figura_2/storico_2026-10-28/2c/`: audit delle diverse versioni 2C, verifiche finali, tabelle di decoding, CKA, ARI e silhouette. Il nome della cartella è storico, ma contiene gli artefatti disponibili della 2C.
- `results/stime_condivise_1e_ext4_2d/tabelle_presentazione/Tabelle_Figura_2D_Ext4.html`: otto tabelle statiche pronte da copiare. Friedman con permutazioni entro seed e Holm per i due esiti della 2D e la consistenza fra ratti. Test globale, senza attribuzione a coppie di metodi. La consistenza fra run è descrittiva: le 90 coppie condividono 10 seed.

### Baseline e approfondimenti sui ratti

- CEBRA benchmark principale **840 configurazioni**, campagna manifold **252**. L'estensione conv-piVAE 1E/Ext4 ha chiuso le **48 celle** mancanti a 1.000 epoche. I fit a 600 epoche costituiscono un altro protocollo. Le due emissioni piVAE possono condividere il checkpoint. L'emissione con label a inferenza resta esclusa dal decoding.
- La Soft comportamentale storica e il corrispondente shuffle hanno **144 fit ciascuno**. Separare nel report il decoding della label vera sul TEST dalla lettura della label permutata sul TRAIN. La geometria della sfera è una diagnostica, non una prova di memoria delle label.
- La griglia di temperature su Achille ha **108/108** configurazioni. Il controllo con permutazione neurale ha **3/3**. Ottimizzazione e diagnostica si trovano in `results/parameter_optimization/`. Il ramo Soft Time corrente usa il target gaussiano centrato a +10 bin entro trial nei fit dei ratti. Le vecchie condizioni Time restano storiche.
- Riduzione del campionamento Achille **54/54** celle nel confronto su split. I contesti Transformer allargati sono un pilota: sei fit ridotti completati. La variante completa degli stessi contesti si è fermata, su richiesta, a tre fit su sei.
- La Soft ibrida CEBRA–SoftCLT in `results/new_loss/achilles_softclt_cebra/` è uno studio distinto. Sono documentati quattro fit principali a $k=32$, quattro per shuffle per variabile e due controlli solo comportamento. Lo shuffle congiunto scende vicino al caso per la direzione assegnata, a fronte di una piccola campagna con un solo seed/fold. La griglia estesa su $k$ e la baseline CEBRA strettamente appaiata per supporto e costo restano aperte.

## Scimmia — Figura 3 ed Ext8

| Pannello | Risultato presente | Cosa resta |
|---|---|---|
| 3A | Movimenti attivi e passivi, pannello descrittivo. | Nessun fit. |
| 3B | Tavola standard con CEBRA Direction, CEBRA Time, un conv-piVAE, t-SNE e UMAP. Tavola Soft con Direction e Time a +100 ms per CNN e Transformer. Le traiettorie sono medie sui 193 trial attivi. | Il riquadro Direction Soft riusa i fit con contesto storico ai bordi dei trial. Fissare questo dettaglio nella didascalia se serve una dichiarazione uniforme sui confini. |
| 3C–3G | Grafici di CEBRA e delle due reti Soft. C/G posizione XY, D tempo, E direzione nei passivi, F direzione e condizione attivo/passivo. | La **3D Soft** usa ancora la loss temporale precedente. Una sostituzione coerente deve rispettare il supporto, la dimensione e la visualizzazione del pannello. |
| 3H | **225 risultati**, 45 celle aggregate. CEBRA, Soft CNN e Transformer. Posizione XY, direzione e attivo/passivo, cinque dimensioni e seed 42–46. Uno split fissato con decoder su TRAIN e punteggi TEST. Tavola a punti, matrice e tre pannelli separati. | La 3H a campionamento ridotto non è stata stimata. Un pilota 4D seed 42 richiederebbe **6 fit**. L'estensione Time + Behavior a +100 ms richiede una decisione sulla loss e sul target attivo/passivo. |
| 3I | Esempi di traiettorie XY predette su trial TEST, inclusa la coppia CEBRA/Soft 16D. | Scegliere la coppia finale e dichiarare il supporto comune usato nella sovrapposizione. |
| Ext8a–c | Tavole InfoMSE CEBRA e Soft CNN/Transformer per direzione, posizione e tempo. | Controllare le didascalie se la Soft temporale deve essere aggiornata anche qui. |
| Ext8d/e | Time course della direzione, e curve di loss Soft già renderizzate. Le curve ufficiali CEBRA sono riferimenti pubblicati, con obiettivi e scale differenti. | Tenere distinta la replica dei controlli loss CEBRA dalla loro visualizzazione da file di riferimento. |
| Ext8f | Esiste il plot CEBRA. Sono presenti **100 manifest e 100 punteggi Soft TEST**, 50 CNN e 50 Transformer, nei fit `all_train` di `results/monkey_ed8_soft_matched_v1/`. Il precedente stato del renderer contava 14/100. | **Verificare gli hash dei 100 fit, rigenerare i pannelli Soft e il confronto con CEBRA, aggiornare stato e provenienza.** Partire dai file registrati, non da una nuova campagna di training. |

Nella 3H attivo/passivo è il **target del decoder** a partire da embedding allenati sul compito XY con trial misti. In Ext8f le combinazioni delle etichette sono diverse. Per questo i risultati 3H e Ext8f non sono intercambiabili. Anche le maschere di bordo dei modelli 3H salvati lasciano numeri di righe leggermente diversi per CEBRA e Soft.

### Soft Time e campionamento sulla scimmia

- Quattro seed, kNN36 sui trial TEST. A 10/100 ms il $R^2$ XY medio è **0,617/0,575** per CEBRA Time e **0,231/0,713** per Soft Time Transformer ridotto.
- A +100 ms, il confronto Soft **ridotto vs completo** a 10.000 update dà $R^2$ **0,713 vs 0,730** e tempo medio **136 vs 441 s**.
- Per il contesto in ingresso **10/20/40 ms**, a offset fisso +100 ms e seed 42, il $R^2$ XY è **0,728/0,536/0,571** e il tempo GPU è **130/190/291 s**. La scelta corrente è 10 ms di ingresso e +100 ms di offset. Sul contesto vale per un seed. L'esecuzione CPU è stata fermata e sostituita da due fit GPU completi.
- Esiste un pilota **Time + XY** ridotto con il Transformer, seed 42. Non copre la griglia della 3H. Le fonti sono in `results/figura_3/b/stime/`.

## Schede tecniche delle configurazioni usate

Le dimensioni della tabella sono quelle apprese prima di scegliere le coordinate da mostrare. I budget sono aggiornamenti dell'ottimizzatore, salvo dove sono indicate epoche. Le impostazioni descrivono i fit locali documentati nei manifest. I file e le versioni di riferimento dei singoli pannelli sono elencati nelle sezioni precedenti.

### Struttura delle reti e definizione della loss

| Modello | Ingresso, blocchi e uscita |
|---|---|
| CNN Offset10 | Una finestra × canali. Nel percorso Soft compatibile con Offset10, convoluzione valida di kernel 2 e GELU, tre blocchi residui con convoluzione di kernel 3 e GELU, poi convoluzione di kernel 3 che lascia una sola posizione temporale. Larghezza usata nei fit Soft: 32 canali nascosti. L'uscita viene normalizzata L2. Un contesto più ampio viene ritagliato ai 10 bin centrali da questo encoder. |
| Transformer Soft | Proiezione lineare canali → 64 per bin, posizione sinusoidale, due blocchi encoder con quattro teste, feed-forward 64 → 256 → 64, GELU, dropout 0,1. Media delle uscite sui bin, proiezione lineare alla dimensione latente e normalizzazione L2. Nei manifest standard `max_length=4096` è la capacità della codifica posizionale. La finestra effettiva è di 10 bin nei fit standard e di 20 o 40 nei piloti specifici. |
| Conv-piVAE | Encoder convoluzionale e prior latente condizionato, osservazione Poisson, `gen_nodes=60`, due blocchi flow. Le due medie $q(z\mid x)$ e $q(z\mid x,u)$ sono uscite dello stesso checkpoint. Nei ratti le label del prior sono posizione e indicatori di direzione. In 3B il prior è discreto sugli otto target. |

Per la Soft, $P_{ij}=\mathrm{softmax}_j(z_i^\top z_j/\tau_{\mathrm{emb}})$ sui candidati ammessi per la riga, escluso l'autoabbinamento. La loss è $-\mathrm{mean}_i\sum_j Q_{ij}\log P_{ij}$. La temperatura embedding regola il contrasto fra i logit, mentre la temperatura metadata regola le affinità di $Q_B$. Nella Soft Time nuova $Q_T$ usa una gaussiana sul residuo $(t_j-t_i)-\Delta$, con centri e bordi gestiti dal sampler descritto sopra. In particolare, per il congiunto corrente $H(Q)$ è l'entropia del mix di due distribuzioni. Le diagnostiche riportano $KL(Q\|P)=CE(Q,P)-H(Q)$.

Le impostazioni standard Soft sono Adam, LR 3e-4, beta 0,9/0,999, epsilon 1e-8, weight decay 0, 10.000 aggiornamenti e temperatura embedding 1. La temperatura comportamentale standard è 0,5. La CNN e il Transformer usano le stesse impostazioni di loss dove il confronto è appaiato. L'architettura è in [recovered_encoders.py](user_soft/recovered_encoders.py).

### Ratti

| Pannello | Fit e parametri verificati | Supporto e lettura |
|---|---|---|
| 1D / Ext3, CEBRA | Offset10 3D, coseno, batch 512, LR 3e-4, offset 10. Time `conditional=time`, 4.000 update, $\tau=2{,}25$. Position + Direction `time_delta`, 10.000 update, $\tau=1$. | Registrazione completa, seed 42. Bin da 25 ms, 10 bin in ingresso. Posizione usata per il colore e direzione per la scelta della scala cromatica. |
| 1D / Ext3, conv-piVAE e manifold | Conv-piVAE 2D, finestra 10 bin, batch richiesto 200, LR 2,5e-4, 1.000 epoche, checkpoint terminale. t-SNE 2D su finestre appiattite, coseno, perplexity 30, init PCA, LR auto, 1.000 iterazioni. UMAP 2D, coseno, 31 vicini, `min_dist=0.99` nel ramo `window10_flat`. | Conv-piVAE mostrato come $q(z\mid x)$. t-SNE e UMAP usano 250 ms con passo 25 ms e 225 ms di sovrapposizione. Per Achille risultano 120 canali, 1.200 feature per finestra e 10.169 finestre complete su 10.178 righe. |
| 1D / Ext3, Soft | CNN e Transformer 3D, seed 42, parametri Soft standard. Time con $\Delta=+10$, $\sigma_T=2$ bin e 512 ancore. Position + Direction con la Soft comportamentale originale, in modalità completa o 256 ancore + fino a 256 candidati condivisi. | Registrazione completa. Le tavole usano Time e Position + Direction. Il ramo Time ridotto usa 512 candidati condivisi. Il ramo comportamentale storico può avere finestre al confine dei trial. |
| 1E / Ext4 / 2D, CEBRA | Offset10 con 32 unità, 3D, batch 512, Adam LR 3e-4, offset 10. Time: 4.000 update, $\tau=2{,}25$. Position + Direction e ibrido: 10.000 update, $\tau=1$, `time_delta`. Il congiunto imposta `hybrid=true`. | Tre split per trial, seed 42–51. La 1E e Ext4 leggono consistenza sul TRAIN. La 2D legge decoding TEST. |
| 1E / Ext4 / 2D, Soft | CNN e Transformer 3D, parametri Soft standard. Time e congiunto dalle campagne ridotte, $\Delta=+10$, $\sigma_T=2$; nel congiunto 0,5 Time + 0,5 Behavior. Position + Direction dalla campagna completa di riferimento. | Tre split e 10 seed. I fit a campionamento completo di Achille consentono il confronto separato Time/ibrido. Gli embedding 32D dei protocolli storici sono un ramo distinto. |
| 1E / Ext4 / 2D, altre baseline | Conv-piVAE 2D, prior continuo, LR 2,5e-4, 1.000 epoche, minimo loss VALID, senza arresto anticipato. Batch richiesto 200, dimensione effettiva dipendente dalle righe del fold. UMAP 2D coseno, 24 vicini, `min_dist=0.0001`. t-SNE 2D coseno, perplexity 30, init PCA, 1.000 iterazioni, LR auto. PCA 2D con `covariance_eigh`, un fit per ratto/fold. | Finestra 10 bin, passo 1, con trasformazioni VALID/TEST dopo il fit TRAIN. Le campagne piVAE storiche a 600 epoche restano separate. La GPU RTX 3080 per piVAE è registrata nell'ambiente `pivae_tf` con TensorFlow/Keras 2.10. |
| 2B, CEBRA e Soft | CEBRA Time 3D, $\tau=1{,}12$, `time`; CEBRA congiunto 5D, $\tau=1$, `time_delta` e `hybrid=true`. Entrambi Offset10/32, batch 512, LR 3e-4, 10.000 update e offset 10. Soft CNN e Transformer 3D, parametri standard, Time e congiunto, campionamento completo e ridotto. | Achille intero, seed 42. Nel congiunto CEBRA si vedono, nell'ordine, le coordinate 2, 3 e 1. Le tavole salvate delle condizioni Position e shuffle appartengono a sorgenti separate. |
| 2C, reale e shuffle | Il ramo trial-safe a caratteristiche continue su Achille e Gatsby usa CEBRA 3D, batch 512, 10.000 update, LR 3e-4, $\tau=1$, `time_delta` a 10 bin con donor entro trial. Le condizioni Soft di confronto usano $\tau_{\mathrm{emb}}=1$ e $\tau_B=0{,}5$. | Un seed e un fold nel confronto principale. Finestre di ingresso dentro il trial. Il match finale di `time_delta` può scegliere un positivo da un altro trial del TRAIN. Nello shuffle, permutazione fissa sul TRAIN del target attivo, con posizione e direzione spostate congiuntamente nel congiunto. |

Per il decoder 2D, kNN coseno con $k\in\{1,4,9,16,25\}$, scelto sul VALID tramite il $R^2$ congiunto. Una regressione stima la posizione e un classificatore stima il verso, poi la predizione viene ricomposta con i due indicatori di direzione. Per 1E ed Ext4, la consistenza fra ratti usa le rappresentazioni medie in 100 bin di posizione per direzione e una regressione lineare con intercetta, fittata e valutata sul TRAIN. La consistenza fra run appaia per ID le righe TRAIN dello stesso ratto/fold. Il codice di misura e il controllo incrociato sono in [rat_rebuild_1e_ed4_metrics.py](cebra_replica/rat_rebuild_1e_ed4_metrics.py) e [rat_rebuild_1e_ed4_qa.py](cebra_replica/rat_rebuild_1e_ed4_qa.py).

### Scimmia e controlli Extended Data 8

| Pannello | Fit e configurazione | Uso delle etichette e supporto |
|---|---|---|
| 3B, CEBRA | Offset10, 4D, coseno, $\tau=1$, batch 512, LR 3e-4, 10.000 update, offset 10 bin da 1 ms, seed 42. `time` per Time, `time_delta` su target discreto per Direction. | Fit sui 193 trial attivi. Traiettorie medie per direzione su due coordinate del latente. Nel pannello corrente, coordinate 3 e 1 per Direction, 1 e 2 per Time. |
| 3B, conv-piVAE e manifold | Conv-piVAE 4D, 10 bin × 65 canali, otto categorie, Poisson, LR 5e-4, batch richiesto 200, 600 epoche, checkpoint con minima validation loss. t-SNE e UMAP 2D su vettori da 65 canali per bin già smussati: coseno, t-SNE perplexity 30, init PCA, 1.000 iterazioni, LR auto; UMAP 24 vicini, `min_dist=0.0001`. | Conv-piVAE fittato sui trial attivi TRAIN con VALID, esportato su tutti gli attivi. Si mostra una sola emissione, $q(z\mid x,\mathrm{direction})$. Manifold fittati sui trial attivi completi senza label. Iperparametri manifold locali. |
| 3B, Soft | CNN e Transformer 4D, seed 42, 10 bin × 65 canali, batch 512, Adam a 3e-4, 10.000 update, $\tau_{\mathrm{emb}}=1$. Time con $\Delta=+100$ bin e $\sigma_T=2$, entro trial. Direction dalla Soft categorica con $\tau_B=0{,}5$. | Traiettorie medie per direzione sui trial attivi. Time usa l'unione completa per la tavola corrente. I fit Direction mostrati usano contesto `legacy_concat`. La tavola 10/100 ms e le misure held-out sono confronti distinti. |
| 3C / 3D / 3E / 3F / 3G | Riferimenti descrittivi CEBRA Offset10, coseno, $\tau=1$, batch 512, LR 3e-4, 10.000 update, offset 10, seed 42. Soft CNN/Transformer con temperature standard. C: XY attivi 3D. D: Time attivi 3D. E: direzione passivi 4D. F: direzione + attivo/passivo, dati misti 4D. G: XY, dati misti 4D, dal fit CEBRA corretto `position_only`. | In G si possono colorare o dividere le traiettorie per attivo/passivo dopo il fit XY. In D la Soft salvata usa ancora il tempo concatenato legacy, mentre CEBRA usa `conditional=time`. |
| 3H | CEBRA Offset10 con coseno, `time_delta`, offset 10, $\tau=1$, batch 512, LR 3e-4, 10.000 update. Soft CNN e Transformer con campionamento comportamentale standard e temperature 1/0,5. Griglia 3/4/8/16/32D, seed 42–46. kNN uniforme coseno, $k=36$. | Uno split fisso. Position XY e Direction sugli attivi, con 141/26/26 trial TRAIN/VALID/TEST. Attivo/passivo sui trial misti con fit XY. Il decoder apprende solo sul TRAIN. Nella tabella, XY è $R^2$ e le altre due misure sono accuratezze. I punteggi per seed mantengono le numerosità effettive dei singoli supporti. |
| 3I | Esempi dal decoder kNN coseno e dai checkpoint held-out. È presente un confronto CEBRA/Soft 16D. | Traiettorie XY su trial TEST selezionati. Le statistiche globali restano quelle di 3H. |
| Ext8a–d | Soft a–c 2D su tutto l'attivo, seed 42, con target rispettivamente direzione, XY e tempo storico. Standard CNN e Transformer, batch 512, Adam a 3e-4, 10.000 update, temperature 1/0,5. Il ramo d riusa il decoding Direction 4D, cinque seed. | Gli embedding di a–c alimentano InfoMSE. I riferimenti CEBRA e le nuove misure Soft hanno fonti distinte. |
| Ext8e | Soft 32D su registrazioni complete. Il piano comprende attivi e misti, condizioni singole/congiunte e shuffle Position; 30 fit Soft programmati fra le due reti. | Curve di loss per condizione. Le curve CEBRA provengono dal riferimento HDF5. Il confronto assoluto fra CE e InfoNCE dipende dalla definizione della loss e dai candidati. |
| Ext8f | Soft CNN e Transformer, 3/4/8/16/32D, cinque seed, due fit per rete/dimensione/seed: `ap+position` e `ap+direction`. Batch 512, Adam a 3e-4, 10.000 update, temperature 1/0,5. Nel manifesto `ap+position` verificato, pesi 0,5 XY euclideo e 0,5 AP categorico. | Fit sui trial misti TRAIN e punteggi sui trial TEST. A differenza della 3H, qui AP entra già nel target contrastivo. Sono presenti 100 score con metadati. Restano controllo di provenienza e rendering. |

In 3H i trial TEST coincidono per metodo entro compito. Per posizione e direzione, lo stesso insieme di 26 trial produce 15.600 righe CEBRA e 15.366 righe Soft dopo le maschere di bordo. Per attivo/passivo, i 46 trial producono 27.600 righe CEBRA e 27.186 righe Soft. Un confronto a parità di singola riga richiederebbe l'intersezione degli ID.

### Esperimenti separati dalle figure principali

| Esperimento | Disegno, parametri e confronto |
|---|---|
| Temperatura e shuffle neurale, Achille | Fold 0, seed 42, 3D, input 10 × 25 ms trial-safe, batch 512, Adam 3e-4 e 10.000 update. Griglia $\tau_{\mathrm{emb}}\in\{0{,}5,1,2\}$ e $\tau_B\in\{0{,}1,0{,}5,1\}$, moltiplicata per tre target (posizione, direzione, congiunto), reale/shuffle e due encoder: 108 celle. A parte tre controlli permutando le righe neurali in corrispondenza delle label reali. kNN coseno fisso 36. |
| Diagnostica della geometria | Griglia sferica a celle di uguale area 12 × 24. Occupazione = quota di celle con almeno un punto. Concentrazione $R$ = norma della media dei vettori unitari. Raggio 95% = percentile 95 degli angoli dalla direzione media. Antipodi = quota di coppie con coseno $\leq -0{,}9$. Si riportano anche entropia della griglia e rango effettivo. Per leggere memoria nello shuffle si decodificano le label assegnate al fit. |
| Riduzione candidati, Achille | 54 celle correnti = tre target, due reti, tre split e seed 42/44/47. $\Delta=+10$ nelle condizioni Time; $+20$ è stato archiviato. 10.000 update. Il runtime degli aggiornamenti ridotti e il tempo registrato dai comparatori storici hanno ambiti di misura differenti. Prove con contesto Transformer 20/40 bin, separate dalla griglia. |
| Pilota CEBRA–SoftCLT, Achille | Seed 42/fold 0, CNN Offset10/32, 3D, Adam 3e-4, $\tau_{\mathrm{emb}}=0{,}5$, 10.000 update. TRAIN/VALID/TEST interni 6.642/1.336/1.822. 512 ancore, 512 negativi condivisi, 32 vicini neurali da trial diversi ($\tau_N=0{,}1$), offset temporale di 10 bin. Per l'ibrido i pesi tempo/neurale/comportamento sono 0,25/0,25/0,50. Per Time + Neural sono 0,25/0,75/0. Posizione usa i donor di `time_delta` entro trial, Direction usa la categoria, il congiunto cerca nella categoria dell'ancora. Il positivo finale può essere scelto fuori dai 32 vicini. La griglia $k=8/16/32/64$ resta aperta. |
| Piloti temporali scimmia | Time offset 10 o 100 ms su input standard di 10 bin. A offset +100 ms è disponibile il confronto completo/ridotto a quattro seed e il confronto tra input 10/20/40 ms al seed 42. Il pilota ridotto Time + XY è a un seed. I punteggi kNN36 sui trial TEST e i confronti di tempo sono riportati sopra. |

Per riprodurre le schede, partire dai manifest nelle cartelle di campagna già elencate. Per 2B consultare `PROVENANCE_SOFT_TIME_HYBRID.json`, per 3B `RIFERIMENTI_CEBRA_BASELINES.json` e `Figure_3b_Soft_PROVENANCE.json`, per 3H `Figure_3h_seed_scores.csv` con il puntatore a ogni risultato e per Ext8 `results/monkey_ed8_soft_matched_v1/PLAN.json`. Queste fonti sono locali. I percorsi di codice versionato per le parti scimmia sono [cebra_replica/monkey](cebra_replica/monkey) e [user_soft](user_soft).

## Qualità dei dati e priorità

1. **Chiudere Ext8f prima di spendere GPU.** La differenza fra 14 nel vecchio stato e 100 punteggi su disco è un disallineamento del postprocessing. Verificare le combinazioni, gli hash e la corrispondenza delle label prima del plot.
2. **Riparare la provenienza dei percorsi spostati.** Su 67 JSON di stato/provenienza controllati nelle cartelle attive e storiche delle figure, 11 non passano il parser per escape di percorso, soprattutto 2C ed Ext8. I JSON nuovi di consistenza e della 3B/3H sono leggibili. Conservare gli hash dei genitori e correggere solo le stringhe dei percorsi, con un registro dei file modificati. I risultati delle campagne non vanno dedotti dallo stato malformato.
3. **Scegliere il perimetro finale di 2B/2C e 3D.** Sul ramo 2C verificare la differenza tra finestra neurale entro trial, donor entro trial e scelta del positivo finale. Un controllo shuffle va interpretato rispetto all'etichetta effettivamente decodificata.
4. **Decidere quali aggiunte valgono i fit.** Candidati a basso costo: Soft Time completo per gli altri ratti in Ext3 e pilota ridotto 4D della 3H. Position + Direction ridotto per tutti gli split dei ratti e 3H Time + Behavior sono estensioni, non blocchi per la versione corrente.
5. **Tenere ciascuna conclusione legata al suo protocollo.** Consistenza TRAIN, decoding TEST e geometria full recording rispondono a domande diverse. Registrare dimensione allenata, coordinate mostrate, supporto comune, configurazione di campionamento e seed. In particolare i confronti locali con gli autori possono differire per fit, iperparametri e maschere.

## Repository

Il codice corrente è in `codice/figura_2c_trial_safe/`, `cebra_replica/`, `user_soft/` e `reproduction/figure2_bc/`. Le cartelle di lavoro locali, i dati grezzi, i cloni upstream, i checkpoint, gli embedding, i punteggi per run, i log, gli audit grezzi e i PDF duplicati restano nella copia di lavoro. I PNG selezionati nella galleria sono copie da consultazione. Nessun fit è stato lanciato per questo audit.
