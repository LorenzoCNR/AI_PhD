# Galleria delle figure

I PNG qui sotto sono copie per consultazione. Le sorgenti ad alta risoluzione e i PDF restano nella copia di lavoro.

| Pannello | PNG correnti |
|---|---|
| 1D (Achille) | [Standard](Figure_1/FIGURE1D_ACHILLES_STANDARD.png) · [Soft completo](Figure_1/FIGURE1D_ACHILLES_SOFT_FULL.png) · [Soft ridotto](Figure_1/FIGURE1D_ACHILLES_SOFT_RIDOTTO.png) |
| 1E | [Baseline](Figure_1/FIGURE1E_BASELINES.png) · [Soft](Figure_1/FIGURE1E_SOFT.png) |
| Ext3 | [Standard e Soft per i quattro ratti](Extended_Data/ED3/) |
| 2B | [Achille: Time e ibrido](Figure_2/FIGURE2B_ACHILLES_SOFT_TIME_HYBRID.png) |
| 2D | [Achille](Figure_2/FIGURE2D_ACHILLES_DECODING.png) · [Buddy](Figure_2/FIGURE2D_BUDDY_DECODING.png) · [Cicero](Figure_2/FIGURE2D_CICERO_DECODING.png) · [Gatsby](Figure_2/FIGURE2D_GATSBY_DECODING.png) |
| Ext4 | [Consistenza per i quattro ratti](Extended_Data/ED4/) |
| 3B | [Standard con un conv-piVAE](Figure_3/FIGURE3B_STANDARD.png) · [Soft Direction e Time a 100 ms](Figure_3/FIGURE3B_SOFT.png) |
| 3H | [Punti e mediane](Figure_3/FIGURE3H_CURRENT.png) · [Matrice](Figure_3/FIGURE3H_MATRIX.png) · [Posizione](Figure_3/FIGURE3H_POSITION.png) · [Direzione](Figure_3/FIGURE3H_DIRECTION.png) · [Attivo/passivo](Figure_3/FIGURE3H_ACTIVE_PASSIVE.png) |
| Ext8 | [Riferimenti e consegne precedenti](Extended_Data/ED8/) |

La 2C ha più versioni, tutte documentate nell'audit; la tavola finale deve ancora essere scelta. Per Ext8f il riepilogo Soft con i nuovi punteggi non è ancora incluso.

### Dati numerici delle figure dei ratti

- **1E.** Un valore per cella delle due matrici di consistenza tra ratti sul TRAIN. `rat` e `peer` indicano rispettivamente la riga e la colonna. `mean_r2_percent` è il valore in percentuale prima dell'arrotondamento a una cifra nel pannello. [CSV 1E](Figure_1/FIGURE1E_MATRIX_VALUES.csv)
- **2D.** Un punto per metodo, ratto, seed e metrica sui trial held-out. Ogni punto è la media dei tre fold e il segno arancione è la mediana dei punti del metodo. `test_total_r2` è l'R² congiunto di posizione e direzione in percentuale. `test_position_error_cm` è l'errore mediano assoluto di posizione in centimetri, mediato sui fold. [CSV 2D](Figure_2/FIGURE2D_DECODING_POINTS.csv)
- **Extended Data 4.** Un punto per confronto di consistenza sul TRAIN, in R² percentuale. `peer` indica l'altro ratto per `train_cross_subject_r2` e l'altro seed per `train_run_r2`. Il segno arancione è la mediana dei punti del metodo. [CSV Extended Data 4](Extended_Data/ED4/ED4_CONSISTENCY_POINTS.csv)
