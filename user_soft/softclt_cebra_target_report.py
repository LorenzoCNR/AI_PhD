"""Compare the target-specific fits with frozen CEBRA and replay delta_p draws."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from . import softclt_cebra_achilles_report as report
from . import softclt_cebra_target_shuffle as targets


pilot, grid = targets.pilot, targets.grid
OUTPUT = targets.OUTPUT / "report"
TARGET_LABELS = {"position": "Posizione", "position_direction": "Posizione + direzione",
                 "direction": "Direzione"}
ROLES = ("real", "shuffle")
METHODS = ("Soft ibrida", "CEBRA-Behavior")


def new_folder(target, role):
    base = pilot.OUTPUT / "k_32" if target == "position_direction" else targets.OUTPUT / target
    return base / f"hybrid_{role}"


def cebra_folder(target, role):
    base = grid.RAT_PARENT / "2c_cebra_continuous_trial_safe/fits/split/achilles/cebra_cnn"
    return base / (target if role == "real" else f"{target}_shuffled")


def active_labels(target):
    return ("position", "direction") if target == "position_direction" else (target,)


def shuffled_rows(train, target):
    path = grid.OUTPUT / "achilles/shared" / f"{target}_TRAIN_PERMUTATION.npz"
    keep = np.flatnonzero(train["valid_mask"])
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["recipient_source_id"], train["source_id"])
        donors = pilot.diagnostic.restrict_permutation(archive["permutation"], keep)
    return donors, grid.sha256(path)


def select_assigned(strict_train, updates, target):
    assigned = {key: strict_train[key].copy() for key in ("position", "direction")}
    for i, key in enumerate(active_labels(target)):
        assigned[key] = updates[:, i].astype(assigned[key].dtype).reshape(assigned[key].shape)
    return assigned


def read_target_results(all_rows, strict):
    rows, archives, label_maps, sources, streams = [], {}, {}, [], []
    device = torch.device("cuda:0")
    keep = np.flatnonzero(all_rows["train"]["valid_mask"])
    for target in TARGET_LABELS:
        donors, permutation_hash = shuffled_rows(all_rows["train"], target)
        for method in METHODS:
            for role in ROLES:
                key = (target, method, role)
                if method == METHODS[0]:
                    folder = new_folder(target, role)
                    record = report.read_json(folder / "FIT_MANIFEST.json")
                    if grid.sha256(folder / "checkpoint.pt") != record["checkpoint_sha256"]:
                        raise ValueError("Soft checkpoint hash mismatch")
                    model = grid.trial_soft.make_model("cnn", 120, 3, device)
                    terminal = pilot.previous.checkpoint_at(folder / "checkpoint.pt")
                    model.load_state_dict(terminal["model"])
                    del terminal
                    embeddings = report.infer(model, strict, device)
                    history = report.read_history(folder / "training_history.csv")
                    streams.append([r["reference_batch_sha256"] for r in history])
                    fit = report.history_metrics(history, pilot.UPDATES, f"hybrid_{role}", record)
                    assigned = select_assigned(strict["train"], np.column_stack([
                        all_rows["train"][label][donors].ravel() for label in active_labels(target)
                    ]), target) if role == "shuffle" else None
                    sampler = record["config"]["behavior_sampler"]
                    hashes = {"checkpoint": record["checkpoint_sha256"], "shuffle_source": permutation_hash}
                    training_rows = len(keep)
                else:
                    folder = cebra_folder(target, role)
                    record = report.read_json(folder / "manifest.json")
                    embeddings, hashes = report.load_reference(folder, strict, "cebra_behavior", record)
                    fit = {"updates": record["updates"]}
                    with np.load(folder / "train_embedding.npz", allow_pickle=False) as archive:
                        take = report.align_ids(archive["source_id"], strict["train"]["source_id"])
                        assigned = select_assigned(strict["train"], archive["training_target"][take], target) \
                            if role == "shuffle" else None
                    settings = record.get("fit_settings", {})
                    sampler = settings.get("effective_dataloader", settings.get("conditional", ""))
                    training_rows = len(all_rows["train"]["source_id"])
                if fit["updates"] != pilot.UPDATES:
                    raise ValueError("Different optimization budget in the target comparison")
                scores = report.evaluate(embeddings, strict, assigned)
                if target != "position_direction":
                    inactive = ("direction_balanced_accuracy" if target == "position" else "position_r2")
                    scores.pop(f"train_assigned_{inactive}", None)
                rows.append(dict(target=target, method=method, labels=role, seed=42, fold=0,
                                 training_rows=training_rows, strict_train=len(keep),
                                 strict_test=len(strict["test"]["source_id"]), behavioral_sampler=sampler,
                                 **fit, **scores))
                archives[key], label_maps[key] = embeddings, assigned
                sources.append(dict(target=target, method=method, labels=role, path=str(folder), hashes=hashes))
                print(f"Evaluated {target} / {method} / {role}", flush=True)
    if not all(s == streams[0] for s in streams):
        raise ValueError("Reference draws differ across target-specific fits")
    return rows, archives, label_maps, sources


def write_delta_diagnostics(train):
    keep = np.flatnonzero(train["valid_mask"])
    trials, times = train["trial_id"][keep], train["time_id"][keep]
    temporal = pilot.batches.temporal_choices(trials, times)
    donors = torch.nonzero(temporal[:, 1] >= 0, as_tuple=True)[0]
    destinations = temporal[donors, 1]
    assert np.all(trials[donors] == trials[destinations])
    assert np.all(times[destinations] - times[donors] == 10)
    sources = train["source_id"][keep]
    position = train["position"].ravel()
    series, all_donors, all_stats = {}, [], []
    for target in ("position", "position_direction"):
        permuted, _ = shuffled_rows(train, target)
        series[target] = {}
        deltas_by_role, counts_by_role = {}, {}
        for role, rows in zip(ROLES, (keep, permuted)):
            delta = position[rows[destinations]] - position[rows[donors]]
            path = new_folder(target, role)
            record = report.read_json(path / "FIT_MANIFEST.json")
            config = record["config"]
            saved = pilot.previous.checkpoint_at(path / "checkpoint.pt")
            generator = torch.Generator().manual_seed(config["behavior_rng_seed"])
            counts = np.zeros(len(donors), dtype=np.int64)
            for _ in range(saved["step"]):
                sampled = torch.randint(len(donors), (config["batch_size"],), generator=generator)
                np.add.at(counts, sampled.numpy(), 1)
            torch.testing.assert_close(generator.get_state(), saved["behavior_rng"], rtol=0, atol=0)
            assert counts.sum() == saved["step"] * config["batch_size"]
            deltas_by_role[role], counts_by_role[role] = delta, counts
            series[target][role] = (delta, counts)
            all_stats.append(dict(
                target=target, labels=role, donors=len(donors), sampled_draws=int(counts.sum()),
                registered_generator_state_exact=True, mean_m=float(delta.mean()),
                sd_m=float(delta.std()), min_m=float(delta.min()), p05_m=float(np.quantile(delta, .05)),
                median_m=float(np.median(delta)), p95_m=float(np.quantile(delta, .95)),
                max_m=float(delta.max()), mean_absolute_delta_m=float(np.abs(delta).mean()),
                sampled_mean_absolute_delta_m=float(np.average(np.abs(delta), weights=counts)),
            ))
            del saved
        for i, donor in enumerate(donors):
            all_donors.append(dict(target=target, donor_start_source_id=sources[donor],
                                   donor_end_source_id=sources[destinations[i]], donor_trial_id=trials[donor],
                                   real_delta_m=deltas_by_role["real"][i], shuffle_delta_m=deltas_by_role["shuffle"][i],
                                   real_draw_count=counts_by_role["real"][i], shuffle_draw_count=counts_by_role["shuffle"][i]))
    report.write_table(OUTPUT / "DELTA_P_DONORS.csv", all_donors)
    report.write_table(OUTPUT / "DELTA_P_SUMMARY.csv", all_stats)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, (target, group) in zip(axes, series.items()):
        bins = np.histogram_bin_edges(np.concatenate([z[0] for z in group.values()]), bins=70)
        for role, (delta, counts) in group.items():
            ax.hist(delta, bins=bins, weights=counts, density=True, histtype="step",
                    color=report.REAL_COLOR if role == "real" else report.SHUFFLE_COLOR,
                    label="Reale" if role == "real" else "Shuffle")
        ax.set(xlabel="Spostamento campionato Δp (m)", ylabel="Densità", title=TARGET_LABELS[target])
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
    fig.suptitle("Achille · spostamenti a +10 bin entro trial")
    return fig


def make_figures(rows, embeddings, label_maps, strict):
    figures = []
    for split in ("train", "test"):
        fig, axes = plt.subplots(3, 4, figsize=(16, 11.5), subplot_kw={"projection": "3d"})
        fig.subplots_adjust(left=.055, right=.82, top=.9, bottom=.065, wspace=.1, hspace=.19)
        column_keys = [(method, role) for method in METHODS for role in ROLES]
        for i, target in enumerate(TARGET_LABELS):
            for j, (method, role) in enumerate(column_keys):
                report.paper_embedding(axes[i, j], embeddings[target, method, role][split], strict[split])
                if i == 0:
                    axes[i, j].set_title(f"{method} · {role}", fontsize=10)
            box = axes[i, 0].get_position()
            fig.text(.027, (box.y0+box.y1)/2, TARGET_LABELS[target], rotation=90, va="center")
        report.paper_colorbars(fig)
        fig.suptitle(f"Achille · {split.upper()} · colori del comportamento reale", fontsize=16)
        figures.append((f"EMBEDDING_{split.upper()}", fig))
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 11.5), subplot_kw={"projection": "3d"})
    fig.subplots_adjust(left=.10, right=.82, top=.88, bottom=.065, wspace=.13, hspace=.22)
    for i, target in enumerate(TARGET_LABELS):
        for j, method in enumerate(METHODS):
            key = (target, method, "shuffle")
            report.paper_embedding(axes[i, j], embeddings[key]["train"], label_maps[key])
            if i == 0:
                axes[i, j].set_title(method)
        box = axes[i, 0].get_position()
        fig.text(.04, (box.y0+box.y1)/2, TARGET_LABELS[target], rotation=90, va="center")
    report.paper_colorbars(fig)
    fig.suptitle("Achille · TRAIN shuffle colorato con le etichette del fit")
    figures.append(("EMBEDDING_SHUFFLE_ETICHETTE_FIT", fig))

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), layout="constrained")
    for col, target in enumerate(TARGET_LABELS):
        group = [r for r in rows if r["target"] == target]
        for ax, metric, title in zip(axes[:, col], report.METRICS, ("R² posizione", "Balanced accuracy direzione")):
            for i, row in enumerate(group):
                ax.scatter(i, row[f"test_{metric}"], s=44, marker="o" if row["method"] == METHODS[0] else "D",
                           color=report.REAL_COLOR if row["labels"] == "real" else report.SHUFFLE_COLOR)
            ax.set_ylabel(title)
            ax.set_xticks(range(4), ["Soft\nreale", "Soft\nshuffle", "CEBRA\nreale", "CEBRA\nshuffle"])
            ax.grid(axis="y", alpha=.22)
        axes[0, col].set_title(TARGET_LABELS[target])
    fig.suptitle("Achille · decoding sui trial TEST comuni")
    figures.append(("DECODING_CEBRA", fig))

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True, layout="constrained")
    ratios = []
    for col, target in enumerate(TARGET_LABELS):
        for i, method in enumerate(METHODS):
            locator = new_folder if i == 0 else cebra_folder
            blocks = [report.loss_blocks(locator(target, role)) for role in ROLES]
            ratio = report.relative_loss(method, "Cross-entropy" if i == 0 else "InfoNCE nativa", *blocks)
            ratios.append(dict(target=target, **ratio))
            ax = axes[i, col]
            for role, series in zip(ROLES, blocks):
                ax.plot(np.arange(1, len(series)+1)*100, 100*(series[0]-series)/series[0],
                        color=report.REAL_COLOR if role == "real" else report.SHUFFLE_COLOR,
                        label="Reale" if role == "real" else "Shuffle")
            ax.set_title(f"{method} · {TARGET_LABELS[target]}", fontsize=10)
            ax.grid(alpha=.22)
            if col == 0:
                ax.set_ylabel("Calo della loss (%)")
            if i == 1:
                ax.set_xlabel("Aggiornamenti")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Achille · calo rispetto ai primi 100 aggiornamenti")
    figures.append(("LOSS_RELATIVA_CEBRA", fig))
    report.write_table(OUTPUT / "LOSS_RELATIVA_CEBRA.csv", ratios)
    return figures


def main():
    if report.read_json(targets.OUTPUT / "STATE.json")["completed"] != 4:
        raise RuntimeError("Wait for all four target-specific fits")
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_rows, strict = report.strict_splits()
    rows, embeddings, label_maps, sources = read_target_results(all_rows, strict)
    report.write_table(OUTPUT / "CONFRONTO_CEBRA_PER_TARGET.csv", rows)
    grid.atomic_json(OUTPUT / "PROVENIENZA.json", dict(
        inputs=sources, strict_support={key: len(data["source_id"]) for key, data in strict.items()},
        decoder="same cosine kNN36 on TRAIN library; TRAIN queries exclude their trial",
        historical_differences="CEBRA trained on 6885 rows, matching evaluation restricted to strict supports; archived direction used a continuous index; historical times unavailable",
        labels_in_shuffle_plots="only the active variables use assigned labels; inactive variables retain true labels",
    ))
    delta_figure = write_delta_diagnostics(all_rows["train"])
    figures = make_figures(rows, embeddings, label_maps, strict)
    figures.append(("DISTRIBUZIONE_DELTA_P", delta_figure))
    with PdfPages(OUTPUT / "SOFT_CEBRA_PER_TARGET.pdf") as pdf:
        for name, figure in figures:
            report.save_png(figure, OUTPUT / f"{name}.png")
            pdf.savefig(figure, dpi=190)
            plt.close(figure)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
