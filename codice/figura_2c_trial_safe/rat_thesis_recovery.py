"""Recover rat dataset descriptions and saved Behavior learning diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from cebra.datasets.hippocampus import SingleRatTrialSplitDataset, SingleRatDataset
from user_soft.data import eligible_centers, load_official_splits, sha256

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/stime_condivise_1e_ext4_2d/thesis_completion'
RATS = ('achilles', 'buddy', 'cicero', 'gatsby')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    datasets, splits = [], []
    for rat in RATS:
        raw = SingleRatDataset(name=rat, root=ROOT / 'data', download=False)
        all_trials = SingleRatTrialSplitDataset(name=rat, split_no=0, split='all', root=ROOT / 'data')
        for fold in range(3):
            rows = load_official_splits(ROOT, rat, fold)
            for name, row in rows.items():
                centers = eligible_centers(row)
                direction = row.behavior[:, 1:].argmax(axis=1)
                target = set(zip(row.trial_id[centers], row.time_id[centers]))
                anchors = sum((row.trial_id[i], row.time_id[i] + 10) in target for i in centers)
                splits.append(dict(rat=rat, fold=fold, split=name, rows=len(row.neural),
                    trials=len(np.unique(row.trial_id)), strict_windows=len(centers),
                    strict_offset10_anchors=anchors, direction_0=int((direction == 0).sum()),
                    direction_1=int((direction == 1).sum())))
        one = [x for x in splits if x['rat'] == rat and x['fold'] == 0]
        datasets.append(dict(rat=rat, neurons=raw.neural.shape[1], original_bins=len(raw.neural),
            original_duration_s=len(raw.neural)*.025, selected_trial_bins=len(all_trials.neural),
            selected_trial_duration_s=len(all_trials.neural)*.025, trials=len(all_trials.selected_indices),
            bin_ms=25, sampling_hz=40, strict_windows=sum(x['strict_windows'] for x in one),
            direction_0=sum(x['direction_0'] for x in one), direction_1=sum(x['direction_1'] for x in one)))
    pd.DataFrame(datasets).to_csv(OUT/'RAT_DATASET_DESCRIPTION.csv', index=False)
    pd.DataFrame(splits).to_csv(OUT/'RAT_SPLIT_DESCRIPTION.csv', index=False)
    (OUT/'RAT_DATASET_DESCRIPTION.md').write_text('''# Dataset e split dei ratti\n\nConteggi dagli oggetti ufficiali CEBRA caricati dai file locali. `original_bins` conta l'intera registrazione caricata, `selected_trial_bins` i bin selezionati nei trial e `strict_windows` i centri con tutti i 10 bin nello stesso trial e split. Per ogni fold e split la seconda tabella distingue righe, trial, finestre e ancore con finestra +10 ammissibile. Gli encoder storici Behavior usano finestre concatenate con clamp, quindi il numero strettamente interno è un riferimento geometrico e non il numero di finestre effettivamente usate da quel ramo. I conteggi per direzione usano argmax delle due colonne comportamentali. Frequenza 40 Hz, bin 25 ms.\n''', encoding='utf-8')
    base = ROOT/'results/stime_condivise_1e_ext4_2d/full_definitiva'
    loss = pd.read_csv(base/'EXACT_LOSS_ALL.csv')
    behavior = loss[loss['mode'].eq('direction_position')].copy()
    behavior.to_csv(OUT/'POSITION_DIRECTION_LOSS_EVOLUTION.csv', index=False)
    inventory, native = [], []
    for root in (ROOT/'results/rat_paper_fig1e_ed4_6seed_v1/soft/stage01_fit/direction_position',
                 ROOT/'results/rat_paper_fig1e_ed4_10seed_v2/soft/stage01_fit/direction_position'):
        for path in root.rglob('*.pt'):
            try:
                ckpt = torch.load(path, map_location='cpu', weights_only=False)
                config = ckpt.get('config', {})
                losses = ckpt.get('history', ckpt.get('losses', []))
                parts = path.parts
                rat = next((name for name in RATS if name in parts), None)
                architecture = next((name for name in ('cnn', 'transformer') if name in parts), None)
                fold = next((part for part in parts if part.startswith('fold_')), None)
                seed = next((part for part in parts if part.startswith('seed_')), None)
                for item in losses:
                    if isinstance(item, dict) and (item['update'] == 1 or item['update'] % 500 == 0):
                        native.append(dict(rat=rat, architecture=architecture, fold=fold, seed=seed,
                            path=path.relative_to(ROOT).as_posix(), measurement='native_training', **item))
                for item in ckpt.get('diagnostics', []):
                    native.append(dict(rat=rat, architecture=architecture, fold=fold, seed=seed,
                        path=path.relative_to(ROOT).as_posix(), measurement='archived_diagnostic', **item))
                inventory.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=sha256(path),
                    rat=rat, architecture=architecture, fold=fold, seed=seed,
                    step=ckpt.get('step'), native_loss_count=len(losses), diagnostic_count=len(ckpt.get('diagnostics', [])),
                    config_json=json.dumps(config, default=str), error=''))
            except Exception as exc:
                inventory.append(dict(path=path.relative_to(ROOT).as_posix(), error=str(exc)))
    pd.DataFrame(inventory).to_csv(OUT/'POSITION_DIRECTION_CHECKPOINT_INVENTORY.csv', index=False)
    pd.DataFrame(native).to_csv(OUT/'POSITION_DIRECTION_NATIVE_HISTORY.csv', index=False)
    (OUT/'POSITION_DIRECTION_LOSS_REPORT.md').write_text(f'''# Position + Direction — recupero\n\nLa tabella di diagnostica esatta riporta {len(behavior)} righe provenienti dalla campagna definitiva, conservando protocolli, hash, supporto e split. L'inventario censisce {len(inventory)} checkpoint .pt negli archivi storici 6 e 10 seed. Le cronologie di training e diagnostiche archiviate ogni 500 update sono in POSITION_DIRECTION_NATIVE_HISTORY.csv. Sono distinte dalle valutazioni esatte sul pool fisso definitivo. La griglia di temperatura di Achille è separata in `results/parameter_optimization/temperature/achilles/`. Nessun fit è stato avviato.\n''', encoding='utf-8')
    print('Dataset and diagnostics recovered', len(datasets), len(splits), len(behavior), len(inventory), flush=True)

if __name__ == '__main__':
    main()
