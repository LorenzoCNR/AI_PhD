"""Compare ED4 dispersion before/after peer averaging; compute tables only."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "audits/2026-11-17/paper_reference"
CURRENT = ROOT / "results/rat_paper_fig1e_ed4_10seed_v2"
HISTORICAL = ROOT / "results/rat_rebuild_20261027/Figure_1E_ED4"
RATS = ("achilles", "buddy", "cicero", "gatsby")
BASELINES = {"UMAP", "t-SNE", "PCA", "conv-piVAE q(z|x)", "conv-piVAE q(z|x,u)"}
PAPER_NAMES = {
    "cebra-10-b": "CEBRA behavior (position + direction)", "cebra-10-t": "CEBRA time",
    "pivae-10-wo": "conv-piVAE q(z|x)", "tsne": "t-SNE", "umap": "UMAP", "pca": "PCA",
}
METRICS = {
    "train_cross_subject_r2": ("train", "peer_rat"),
    "train_run_r2": ("train_run_consistency", "peer_seed"),
    "test_total_r2": ("test_total_r2", None),
    "test_position_error_m": ("test_position_error", None),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def active(frame):
    return frame[~frame.method.str.contains("time_only", regex=False)].copy()


def local_tables(metric_root):
    files = {
        "train_run_r2": "train_run_consistency.csv",
        "train_cross_subject_r2": "train_cross_subject_consistency.csv",
        "test_total_r2": "heldout_decoding.csv",
        "test_position_error_m": "heldout_decoding.csv",
    }
    tables, inputs = {}, {}
    for metric, name in files.items():
        if metric_root:
            paths = [metric_root / name]
            frame = pd.read_csv(paths[0])
        else:
            source = CURRENT / ("ed4_decoding_10seed_v2" if metric.startswith("test_")
                                else "consistency_scoring_all_models_v2") / name
            paths = [source, HISTORICAL / name]
            frame = pd.concat([pd.read_csv(source), pd.read_csv(paths[1]).query("method in @BASELINES")], ignore_index=True)
        tables[metric] = active(frame)
        for path in paths:
            inputs[str(path.relative_to(ROOT))] = sha256(path)
    return tables, inputs


def array(value):
    if isinstance(value, str) and value.startswith("["):
        return np.fromstring(value[1:-1], sep="," if "," in value else " ")
    return np.asarray([value], dtype=float)


def summary(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite statistic input")
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                variance=float(np.var(values, ddof=1)) if len(values) > 1 else 0.0,
                minimum=float(np.min(values)), maximum=float(np.max(values)))


def add_rows(rows, dataset, method, rat, metric, level, values, n_seeds):
    rows.append(dict(dataset=dataset, method=method, rat=rat, metric=metric,
                     aggregation=level, n_seeds=n_seeds,
                     unit="cm" if metric.endswith("error_m") else "percentage_points",
                     **summary(np.asarray(values) * 100)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/stime_condivise_1e_ext4_2d/variance_audit_20261117/before_extension")
    args = parser.parse_args()
    out = args.output_root.resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Refusing to replace existing audit: {out}")
    out.mkdir(parents=True, exist_ok=True)
    tables, inputs = local_tables(args.metric_root.resolve() if args.metric_root else None)
    rows, points, coverage = [], [], []
    for metric, frame in tables.items():
        peer = METRICS[metric][1]
        for (method, rat), group in frame.groupby(["method", "rat"], sort=True):
            n_seeds = group.seed.nunique()
            fold_counts = group.groupby("seed").fold.nunique()
            if not (fold_counts == 3).all():
                raise RuntimeError(f"Missing fold: {method}/{rat}/{metric}")
            coverage.append(dict(method=method, rat=rat, metric=metric, n_seeds=n_seeds,
                                 n_folds=3, metric_rows=len(group)))
            keys = ["seed"] + ([peer] if peer else [])
            pairs = group.groupby(keys)[metric].mean()
            seeds = pairs.groupby(level=0).mean()
            add_rows(rows, "local", method, rat, metric, "unaveraged_fold_points", group[metric].values, n_seeds)
            add_rows(rows, "local", method, rat, metric, "fold_mean_peer_points", pairs.values, n_seeds)
            add_rows(rows, "local", method, rat, metric, "fold_and_peer_mean_per_seed", seeds.values, n_seeds)
            for key, value in pairs.items():
                seed, peer_value = key if isinstance(key, tuple) else (key, "")
                points.append(dict(dataset="local", method=method, rat=rat, metric=metric,
                                   seed=seed, peer=peer_value, fold_mean_value=float(value * 100)))

    official_parameters = {}
    for path in sorted((REFERENCE / "results_v4").glob("*.csv")):
        raw = path.read_bytes()
        with path.open(encoding="utf-8") as stream:
            index_names = stream.readline().strip().split(",")
        data = pd.read_csv(path, skiprows=1)
        method = PAPER_NAMES.get(path.stem, path.stem)
        official_parameters[path.stem] = json.loads(data[index_names].drop_duplicates().to_json(orient="records"))
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        for metric, (column, peer) in METRICS.items():
            for animal, group in data.groupby("animal"):
                repeats, seed_orders = [], []
                for repeat, fold in group.groupby("repeat"):
                    seed_orders.append(fold.seed.tolist())
                    repeats.append(np.stack([array(v) for v in fold[column]]))
                if len(repeats) != 3 or any(order != seed_orders[0] for order in seed_orders[1:]):
                    raise RuntimeError(f"Paper repeat/seed order mismatch: {path}/{animal}")
                matrices = np.stack(repeats)
                if matrices.shape[2] == 0:
                    continue
                # Exact notebook operation: flatten peers within repeat, then
                # average corresponding entries over the three repeats.
                fold_mean = matrices.mean(axis=0)
                seeds = fold_mean.mean(axis=1)
                rat, n_seeds = RATS[int(animal)], len(seed_orders[0])
                add_rows(rows, "paper", method, rat, metric, "unaveraged_fold_points", matrices.ravel(), n_seeds)
                add_rows(rows, "paper", method, rat, metric, "fold_mean_peer_points", fold_mean.ravel(), n_seeds)
                add_rows(rows, "paper", method, rat, metric, "fold_and_peer_mean_per_seed", seeds, n_seeds)
                for seed, values in zip(seed_orders[0], fold_mean):
                    for peer_index, value in enumerate(values):
                        points.append(dict(dataset="paper", method=method, rat=rat, metric=metric,
                                           seed=seed, peer=peer_index, fold_mean_value=float(value * 100)))

    statistics = pd.DataFrame(rows)
    statistics.to_csv(out / "dispersion_by_aggregation.csv", index=False)
    pd.DataFrame(points).to_csv(out / "fold_mean_comparison_points.csv", index=False)
    plot_points = pd.DataFrame(points).query("dataset == 'local'").copy()
    plot_points["n_folds"] = 3
    plot_points["aggregation"] = "mean over 3 folds; individual peers retained as in official ED4 notebook"
    plot_points["unit"] = np.where(plot_points.metric == "test_position_error_m", "cm", "percent")
    plot_points["metric"] = plot_points.metric.replace({"test_position_error_m": "test_position_error_cm"})
    plot_points = plot_points.rename(columns={"fold_mean_value": "value"})
    plot_points.to_csv(out / "ed4_plot_values_paper_aggregation.csv", index=False)
    plot_summary = plot_points.groupby(["method", "rat", "metric", "unit"])["value"].agg(
        n_points="count", mean="mean", median="median", sd="std", minimum="min", maximum="max",
        q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75)).reset_index()
    seed_counts = plot_points.groupby(["method", "rat", "metric"]).seed.nunique().rename("n_fit_seeds").reset_index()
    plot_summary = plot_summary.merge(seed_counts, on=["method", "rat", "metric"])
    plot_summary["sd"] = plot_summary.sd.fillna(0.0)
    plot_summary.to_csv(out / "ed4_summary_paper_aggregation.csv", index=False)
    matrix = tables['train_cross_subject_r2'].groupby(['method', 'rat', 'peer_rat']).agg(
        mean_r2=('train_cross_subject_r2', 'mean'), n_fit_seeds=('seed', 'nunique'),
        n_folds=('fold', 'nunique'), n_scores=('train_cross_subject_r2', 'size')).reset_index()
    matrix['mean_r2_percent'] = matrix.mean_r2 * 100
    matrix.to_csv(out / 'figure1e_cross_subject_matrix_values.csv', index=False)
    pd.DataFrame(coverage).to_csv(out / "local_seed_fold_coverage.csv", index=False)
    keys = ["dataset", "method", "rat", "metric"]
    paired = statistics.query("aggregation == 'fold_mean_peer_points'").set_index(keys)
    per_seed = statistics.query("aggregation == 'fold_and_peer_mean_per_seed'").set_index(keys)
    aggregation = paired[["n", "sd", "variance"]].join(per_seed[["n", "sd", "variance"]], lsuffix="_peer_points", rsuffix="_seed_means")
    aggregation["sd_ratio_peer_to_seed"] = aggregation.sd_peer_points / aggregation.sd_seed_means.replace(0, np.nan)
    aggregation["variance_ratio_peer_to_seed"] = aggregation.variance_peer_points / aggregation.variance_seed_means.replace(0, np.nan)
    aggregation.reset_index().to_csv(out / "effect_of_peer_averaging.csv", index=False)
    comparison = statistics.query("aggregation != 'unaveraged_fold_points'")
    comparison = comparison.pivot(index=["method", "rat", "metric", "aggregation"], columns="dataset", values=["n", "mean", "sd", "variance"])
    comparison.columns = ["_".join(c) for c in comparison.columns]
    comparison.reset_index().to_csv(out / "local_vs_paper.csv", index=False)

    plotted = ROOT / "results/figura_1/ext4/storico_2026-10-28/processo/metriche/calcoli/ed4_plot_values_all_methods.csv"
    actual = active(pd.read_csv(plotted))
    actual['metric'] = actual.metric.replace({'test_position_error_cm': 'test_position_error_m'})
    actual = actual[actual.metric.isin(METRICS)]
    current_points = []
    for metric, frame in tables.items():
        peer = METRICS[metric][1]
        keys = ["method", "rat", "fold", "seed"]
        folded = frame.groupby(keys)[metric].mean().groupby(["method", "rat", "seed"]).mean()
        for (method, rat, seed), value in folded.items():
            current_points.append(dict(method=method, rat=rat, seed=str(seed), metric=metric, computed=value * 100))
    observed = pd.DataFrame(current_points)
    actual["seed"] = actual.seed.astype(str)
    check = actual.merge(observed, on=["method", "rat", "seed", "metric"])
    check["absolute_difference"] = np.abs(check.value - check.computed)
    check.to_csv(out / "existing_plot_value_check.csv", index=False)

    manifest = dict(status="complete", created_utc=datetime.now(timezone.utc).isoformat(),
        fitting_performed=False, plotting_performed=False,
        metric_root=str(args.metric_root) if args.metric_root else "Existing 10-seed CEBRA/Soft plus historical 6-seed baseline scores",
        ddof=1, scale=100, paper_ref="42e94205fd8a60706f125f91731a8cfe1228f905",
        excluded_soft_conditions=["time_only/cnn", "time_only/transformer"],
        official_parameters=official_parameters,
        plot_values_matched=len(check), plot_value_max_absolute_difference=float(check.absolute_difference.max()),
        interpretation={
            "paper_across_runs": "90 directed seed-pair points, each averaged across 3 repeats; 10 fitted seeds, not 90 independent fits.",
            "local_current_across_runs": "10 seed means for CEBRA/Soft, 6 for scored historical baselines; average peers as well as folds.",
            "paper_across_subjects": "30 seed-by-peer-subject points per rat (10 seeds x 3 other rats), each averaged across repeats.",
            "local_current_across_subjects": "10 or 6 seed means after averaging across the 3 other subjects as well as folds.",
            "decoding": "Both average three splits per seed. There is no extra peer-averaging explanation for decoding dispersion.",
            "seed_numbers": "Paper 0-9, local 42-51; seed labels are different draws, not an intrinsic reason for smaller variance.",
            "splits": "Same intended three-fold trial-wise design; official result tables do not contain trial/source IDs, so exact historical split identities cannot be established from those CSVs.",
            "fit_support": "Paper Methods describe full unlabeled representation fits for UMAP, t-SNE and CEBRA-Time. The local fits are train-only. This changes the experiment despite decoder split counts matching.",
            "causal_limit": "The isolated effect of peer averaging is computed on the same scores. Hyperparameter, support and implementation effects cannot be isolated causally without matched experiments.",
        }, inputs_sha256=inputs, script_sha256=sha256(Path(__file__)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = ["# ED4: audit della dispersione", "", "Il calcolo locale e quello del paper non usano la stessa unita di aggregazione.", "",
        "Il paper mantiene i confronti fra coppie di seed (90 punti) e fra coppie di ratti (30 punti per ratto). Le tabelle locali attuali mediano anche sui partner e mostrano 10 medie per seed, o 6 per le baseline storiche.", "",
        "La tabella seguente usa gli stessi score locali prima e dopo la media sui partner: nessun nuovo fit, nessuna modifica ai risultati.", "",
        "| Ratto | Metodo | Metrica | Punti paper-style | SD paper-style | SD medie seed | Rapporto SD |",
        "|---|---|---|---:|---:|---:|---:|"]
    for index, row in aggregation.iterrows():
        dataset, method, rat, metric = index
        if dataset != "local" or metric not in ("train_run_r2", "train_cross_subject_r2"):
            continue
        ratio = row.sd_ratio_peer_to_seed
        lines.append(f"| {rat} | {method} | {metric} | {int(row.n_peer_points)} | {row.sd_peer_points:.4f} | {row.sd_seed_means:.4f} | {ratio:.2f} |")
    lines += ["", "SD in punti percentuali, ddof=1. I confronti condividono seed/soggetti e non sono osservazioni indipendenti.", "",
        "I CSV ufficiali riportano seed 0-9 e repeat 0-2. I nostri seed sono 42-51 (baseline storiche 42-47). Cambiare i numeri dei seed non garantisce una maggiore o minore varianza.", "",
        "Il disegno e a tre fold per trial, ma mancano gli ID storici del paper per attestare gli stessi identici trial. Inoltre UMAP/t-SNE/CEBRA-Time nel paper sono fit sull'intero dataset senza etichette, mentre localmente sono fit sul train.", "",
        "I parametri CEBRA dei CSV ufficiali 1E/ED4 sono ottimizzati: hidden units 64, batch 20.000, update 1.000; Behavior LR 0.0020507814090484 e temperatura 1.265961498923956; Time LR 0.0028521675677231 e temperatura 3.212991682008965. I nostri fit usano invece 32 hidden, batch 512 e i parametri documentati nel report locale.", "",
        "UMAP 24 vicini/min_dist 0.0001 coincide col benchmark ufficiale 1E/ED4. t-SNE locale perplexity 30 differisce dal benchmark ufficiale perplexity 10 ed early_exaggeration 16.4444. piVAE coincide nei parametri principali di 1.000 epoche, LR 0.00025, batch richiesto 200 e latente 2D.", "",
        "Per il decoding l'aggregazione per seed e su tre split e analoga; una differenza di varianza del decoding non e spiegata dalla media sui partner.", "",
        "La dispersione maggiore con l'aggregazione del paper non rende gli embedding peggiori: cambia la quantita descritta dai punti. Non si deve scegliere l'aggregazione per ottenere una varianza desiderata.", "",
        "Fonti: [codice ufficiale ED4](https://github.com/AdaptiveMotorControlLab/cebra-figures/blob/42e94205fd8a60706f125f91731a8cfe1228f905/src/ExtendedDataFigure4.py), [CSV ufficiali](https://github.com/AdaptiveMotorControlLab/cebra-figures/tree/42e94205fd8a60706f125f91731a8cfe1228f905/data/results_v4), [metodi](https://www.nature.com/articles/s41586-023-06031-6).", ""]
    (out / "LEGGIMI.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k:manifest[k] for k in ("status", "plot_values_matched", "plot_value_max_absolute_difference")}), flush=True)
    print(f"Variance audit saved: {out}", flush=True)


if __name__ == "__main__":
    main()
