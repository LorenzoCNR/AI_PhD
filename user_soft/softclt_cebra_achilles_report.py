"""Evaluate the Achilles hybrid and historical references on aligned trials."""

from __future__ import annotations

import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
import numpy as np
from sklearn.metrics import balanced_accuracy_score, r2_score
from threadpoolctl import threadpool_limits
import torch

from . import diagnose_achilles_neural_behavior_target as diagnostic
from . import softclt_cebra_achilles_pilot as pilot
from . import temperature_grid_achilles_runner as grid
from .plot_achilles_neural_shuffle import COLORS as SHUFFLE_PLOT_COLORS
from .plot_achilles_temperature_comparison import save_png


LABELS = dict(time_only="Solo tempo", time_neural="Tempo + neurale",
              hybrid_real="Ibrido reale", hybrid_shuffle="Ibrido shuffle")
REAL_COLOR = SHUFFLE_PLOT_COLORS["standard"]
SHUFFLE_COLOR = SHUFFLE_PLOT_COLORS["label_shuffle"]
COLORS = dict(time_only=REAL_COLOR, time_neural="#0072B2",
              hybrid_real=SHUFFLE_PLOT_COLORS["neural_shuffle"], hybrid_shuffle=SHUFFLE_COLOR)
PAPER_DIRECTION_CMAPS = ((0, "Left", "cool"), (1, "Right", "viridis"))
PAPER_POSITION_NORM = Normalize(0, 1.6)
SPLITS = ("train", "valid", "test")
METRICS = ("position_r2", "direction_balanced_accuracy")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_history(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def strict_splits():
    all_rows = grid.read_subject("achilles", SPLITS)
    strict = {}
    for split, rows in all_rows.items():
        keep = np.flatnonzero(rows["valid_mask"])
        strict[split] = {key: rows[key][keep] for key in ("source_id", "trial_id", "time_id", "position", "direction")}
        strict[split]["windows"] = rows["prepared"]["windows"][keep]
        strict[split]["provenance"] = rows["provenance"]
    return all_rows, strict


def reference_neighbors(train_z, query_z, train_trials, query_trials=None, k=36):
    """Use only the TRAIN library and omit own-trial examples for TRAIN queries."""
    train_z = train_z / np.linalg.norm(train_z, axis=1, keepdims=True)
    query_z = query_z / np.linalg.norm(query_z, axis=1, keepdims=True)
    graph = []
    with threadpool_limits(limits=2):
        for start in range(0, len(query_z), 256):
            subset = slice(start, start + 256)
            scores = query_z[subset] @ train_z.T
            if query_trials is not None:
                scores[query_trials[subset, None] == train_trials[None, :]] = -np.inf
            selected = np.argpartition(scores, -k, axis=1)[:, -k:]
            if not np.isfinite(np.take_along_axis(scores, selected, axis=1)).all():
                raise ValueError("Too few eligible TRAIN decoder neighbors")
            graph.append(selected)
    return np.concatenate(graph)


def decoding(neighbors, source, target):
    position = source["position"].ravel()[neighbors].mean(1)
    direction = np.asarray([np.bincount(v).argmax() for v in source["direction"][neighbors]])
    return dict(position_r2=float(r2_score(target["position"].ravel(), position)),
                direction_balanced_accuracy=float(balanced_accuracy_score(target["direction"], direction)))


def evaluate(embeddings, strict, assigned=None):
    result = {}
    train = strict["train"]
    for split, z in embeddings.items():
        rows = strict[split]
        if z.ndim != 2 or len(z) != len(rows["source_id"]) or not np.isfinite(z).all():
            raise ValueError(f"Invalid embedding for {split}")
        if not np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=2e-5):
            raise ValueError(f"Expected unit embeddings for {split}")
        nearest = reference_neighbors(embeddings["train"], z, train["trial_id"],
                                      rows["trial_id"] if split == "train" else None)
        result.update({f"{split}_{key}": value for key, value in decoding(nearest, train, rows).items()})
        if split == "train" and assigned is not None:
            result.update({f"train_assigned_{key}": value for key, value in decoding(nearest, assigned, assigned).items()})
        if z.shape[1] == 3:
            cover, shape = grid.spherical_coverage(z), grid.geometry(z)
            result.update({f"{split}_{key}": value for key, value in dict(
                sphere_occupancy_pct=100*cover["equal_area_occupancy_fraction"],
                near_antipodal_pct=100*cover["near_antipodal_pair_fraction_cos_le_minus_0p9"],
                resultant_R=shape["resultant_length"], cap95_deg=shape["cap95_radius_deg_about_mean"],
            ).items()})
    return result


def assigned_labels(all_train, *, strict_shuffle):
    path = grid.OUTPUT / "achilles/shared/position_direction_TRAIN_PERMUTATION.npz"
    keep = np.flatnonzero(all_train["valid_mask"])
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["recipient_source_id"], all_train["source_id"])
        permutation = archive["permutation"]
    donors = diagnostic.restrict_permutation(permutation, keep) if strict_shuffle else permutation[keep]
    return {key: all_train[key][donors] for key in ("position", "direction")}


def infer(model, strict, device):
    model.eval()
    with torch.inference_mode():
        return {split: np.concatenate([grid.trial_soft._encode(model, window.to(device)).cpu().numpy()
                                       for window in rows["windows"].split(512)])
                for split, rows in strict.items()}


def history_metrics(history, step, condition, manifest):
    entry = history[step - 1]
    if int(entry["update"]) != step:
        raise ValueError("Missing or unordered optimizer updates")
    seconds = float(entry["training_seconds"])
    anchors = step * manifest["config"]["batch_size"]
    rows = history[:step]
    return dict(
        updates=step, cross_entropy=float(entry["cross_entropy"]), Q_entropy=float(entry["Q_entropy"]),
        KL_Q_P=float(entry["KL_Q_P"]), training_seconds=seconds, ms_per_update=1000*seconds/step,
        peak_gpu_mib=(manifest["peak_allocated_bytes"] / 1024**2) if step == manifest["updates"] else "",
        mean_distinct_windows=np.mean([int(r["unique_encoded_windows"]) for r in rows]),
        behavior_outside_k_pct=100*sum(int(r["behavior_outside_neural_k"]) for r in rows)/anchors
        if condition.startswith("hybrid_") else "",
        behavior_collision_pct=100*sum(int(r["behavior_positive_collisions"]) for r in rows)/anchors
        if condition.startswith("hybrid_") else "",
        negative_overlap_pct=100*sum(int(r["overlapping_negative_pairs"]) for r in rows) /
        sum(int(r["valid_negative_pairs"]) for r in rows),
    )


def evaluate_fits(output, strict, assigned, device):
    evaluations, final_embeddings, histories, streams = [], {}, {}, []
    for condition in pilot.CONDITIONS:
        folder = output / condition
        manifest = read_json(folder / "FIT_MANIFEST.json")
        if manifest["updates"] != pilot.UPDATES or manifest["checkpoint_sha256"] != grid.sha256(folder / "checkpoint.pt"):
            raise ValueError(f"Unverified final checkpoint for {condition}")
        history = read_history(folder / "training_history.csv")
        if len(history) != pilot.UPDATES:
            raise ValueError(f"Incomplete history for {condition}")
        histories[condition] = history
        streams.append([row["reference_batch_sha256"] for row in history])
        model = grid.trial_soft.make_model("cnn", 120, 3, device)
        for step in pilot.MILESTONES:
            saved = pilot.previous.checkpoint_at(folder / f"model_{step:04d}.pt")
            if saved["step"] != step:
                raise ValueError("Milestone step mismatch")
            model.load_state_dict(saved["model"])
            if step == pilot.UPDATES:
                checkpoint = pilot.previous.checkpoint_at(folder / "checkpoint.pt")
                torch.testing.assert_close(saved["model"], checkpoint["model"], rtol=0, atol=0)
                del checkpoint
            z = infer(model, strict, device)
            evaluations.append(dict(model=condition, label=LABELS[condition], family="new_soft", dimension=3,
                                    training_rows=6642, seed=42, fold=0,
                                    assigned_label_protocol="strict joint shuffle shared by the four new fits",
                                    **history_metrics(history, step, condition, manifest), **evaluate(z, strict, assigned)))
            if step == pilot.UPDATES:
                final_embeddings[condition] = z
                for split, embedding in z.items():
                    metadata = {key: strict[split][key] for key in ("source_id", "trial_id", "time_id", "position", "direction")}
                    if split == "train" and condition == "hybrid_shuffle":
                        metadata.update(fit_position=assigned["position"], fit_direction=assigned["direction"])
                    grid.save_npz(folder / f"{split}_embedding.npz", embedding=embedding, **metadata)
            print(f"Decoded {condition} step {step}", flush=True)
    if not all(stream == streams[0] for stream in streams):
        raise ValueError("Sampled anchors, temporal positives or reference pools differ")
    return evaluations, final_embeddings, histories


def align_ids(file_ids, wanted_ids):
    if len(np.unique(file_ids)) != len(file_ids):
        raise ValueError("Reference contains duplicated source IDs")
    order = np.argsort(file_ids)
    offsets = np.searchsorted(file_ids[order], wanted_ids)
    if np.any(offsets >= len(order)):
        raise ValueError("Reference does not cover the evaluation split")
    take = order[offsets]
    np.testing.assert_array_equal(file_ids[take], wanted_ids)
    return take


def load_reference(folder, strict, kind, manifest):
    embeddings = {}
    hashes = {}
    for split, rows in strict.items():
        path = folder / f"{split}_embedding.npz"
        checksum = grid.sha256(path)
        recorded = (manifest.get("artifacts", {}).get(path.name) or
                    manifest.get("embeddings", {}).get(split, {}).get("embedding_sha256"))
        if recorded is not None and recorded != checksum:
            raise ValueError(f"Historical reference hash mismatch {path}")
        hashes[split] = checksum
        with np.load(path, allow_pickle=False) as archive:
            take = align_ids(archive["source_id"], rows["source_id"])
            for key in ("trial_id", "time_id"):
                np.testing.assert_array_equal(archive[key][take], rows[key])
            if "valid_mask" in archive and not np.all(archive["valid_mask"][take]):
                raise ValueError(f"Historical valid_mask excludes common rows in {path}")
            if kind == "cebra_behavior":
                np.testing.assert_array_equal(archive["window_source_ids"][take],
                                              rows["source_id"][:, None] + np.arange(-5, 5))
            embeddings[split] = archive["embedding_unit"][take]
    return embeddings, hashes


def evaluate_references(strict, all_train):
    references, notes = [], []
    cebra = grid.RAT_PARENT / "2c_cebra_continuous_trial_safe/fits/split/achilles/cebra_cnn"
    time = grid.ROOT / "results/user_soft_rat_v1/stage02_reference/achilles/fold_0/CEBRA-Time/seed_42"
    original_soft = grid.OUTPUT / "achilles/position_direction/cnn"
    old_assigned = assigned_labels(all_train, strict_shuffle=False)
    specs = [
        ("cebra_time", "CEBRA-Time", "cebra_time", time),
        ("cebra_position", "CEBRA-Behavior Posizione", "cebra_behavior", cebra / "position"),
        ("cebra_direction", "CEBRA-Behavior Direzione", "cebra_behavior", cebra / "direction"),
        ("cebra_joint", "CEBRA-Behavior Congiunto", "cebra_behavior", cebra / "position_direction"),
        ("cebra_joint_shuffle", "CEBRA-Behavior Congiunto shuffle", "cebra_behavior",
         cebra / "position_direction_shuffled"),
        ("soft_original", "Soft originale Congiunto", "old_soft",
         original_soft / "observed/embedding_0p5_target_0p1/seed_42"),
        ("soft_original_shuffle", "Soft originale Congiunto shuffle", "old_soft",
         original_soft / "shuffle/embedding_0p5_target_0p1/seed_42"),
    ]
    for name, label, kind, folder in specs:
        manifest = read_json(folder / ("FIT_MANIFEST.json" if kind == "old_soft" else "manifest.json"))
        config = manifest.get("config", {})
        z, hashes = load_reference(folder, strict, kind, manifest)
        assigned = None
        if name == "soft_original_shuffle":
            assigned = old_assigned
        elif name == "cebra_joint_shuffle":
            with np.load(folder / "train_embedding.npz", allow_pickle=False) as archive:
                take = align_ids(archive["source_id"], strict["train"]["source_id"])
                labels = archive["training_target"][take]
                assigned = dict(position=labels[:, 0], direction=labels[:, 1].astype(np.int64))
        seconds = manifest.get("fit_seconds", "")
        updates = manifest.get("updates", config.get("max_updates"))
        references.append(dict(model=name, label=label, family="historical", dimension=z["train"].shape[1],
                               training_rows=len(all_train["source_id"]), seed=42, fold=0, updates=updates,
                               training_seconds=seconds, ms_per_update=1000*seconds/updates if seconds else "",
                               assigned_label_protocol="historical fitted shuffle" if assigned else "",
                               **evaluate(z, strict, assigned)))
        differences = ["fit on 6885 rows, scores on strict common evaluation supports"]
        if kind == "cebra_time":
            differences.append("native 32D, legacy input concatenation")
        if kind == "cebra_behavior":
            differences.append("native 3D, temperature 1.0, continuous index time_delta")
        if kind.startswith("cebra"):
            differences.append("no verified comparable runtime or peak memory in reference manifests")
        if kind == "old_soft":
            differences.append("historical runtime has a different timing protocol")
        notes.append(dict(model=name, source=str(folder), updates=updates, dimension=z["train"].shape[1],
                          difference_from_new_fits=differences, embedding_hashes=hashes,
                          effective_sampler=manifest.get("fit_settings", config.get("input_policy")),
                          timing_available=bool(seconds)))
    return references, notes


def write_table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    grid.write_csv(path, [{key: row.get(key, "") for key in keys} for row in rows])


def paper_embedding(ax, z, rows):
    """Use the direction palettes and range of the saved Achille Figure 2C."""
    for direction, _, cmap in PAPER_DIRECTION_CMAPS:
        keep = rows["direction"] == direction
        ax.scatter(*z[keep].T, c=rows["position"].ravel()[keep], cmap=cmap,
                   norm=PAPER_POSITION_NORM, s=2, rasterized=True)
    ax.set(xlabel="Embedding 1", ylabel="Embedding 2", zlabel="Embedding 3")
    ax.tick_params(labelsize=7)


def paper_colorbars(fig):
    for i, (_, direction, cmap) in enumerate(PAPER_DIRECTION_CMAPS):
        axis = fig.add_axes([.86 + .065*i, .20, .016, .60])
        fig.colorbar(plt.cm.ScalarMappable(norm=PAPER_POSITION_NORM, cmap=cmap), cax=axis,
                     ticks=[0, .5, 1, 1.5], label=f"{direction}: position (m)")


def shuffle_embedding_plot(embedding, strict, assigned, title):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), subplot_kw={"projection": "3d"})
    fig.subplots_adjust(bottom=.13, top=.81, left=.045, right=.81, wspace=.2)
    for ax, rows, panel in zip(axes, (strict, assigned), ("Etichette reali", "Etichette del fit")):
        paper_embedding(ax, embedding, rows)
        ax.set_title(panel)
    fig.suptitle(title)
    paper_colorbars(fig)
    return fig


def plots(output, evaluations, references, embeddings, histories, strict, assigned):
    figures = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for field, label, ax in zip(("cross_entropy", "Q_entropy", "KL_Q_P"), ("Cross-entropy", "H(Q)", "KL(Q‖P)"), axes):
        for name, history in histories.items():
            blocks = np.array([float(r[field]) for r in history]).reshape(-1, 100).mean(1)
            ax.plot(np.arange(1, len(blocks)+1)*100, blocks, label=LABELS[name], color=COLORS[name])
        ax.set(xlabel="Aggiornamenti", title=label)
        ax.grid(alpha=.23)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Achille · convergenza sul train")
    figures.append(("01_CONVERGENZA", fig))

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.3), sharex=True, layout="constrained")
    for col, (split, title) in enumerate((("train", "TRAIN reale"), ("test", "TEST reale"),
                                          ("train_assigned", "TRAIN etichette permutate"))):
        for ax, metric, ylabel in zip(axes[:, col], METRICS, ("Posizione · R²", "Direzione · balanced accuracy")):
            for name in LABELS:
                rows = [r for r in evaluations if r["model"] == name]
                ax.plot([r["updates"] for r in rows], [r[f"{split}_{metric}"] for r in rows], marker="o",
                        ms=3, color=COLORS[name], label=LABELS[name])
            ax.axhline(0 if metric == METRICS[0] else .5, ls=":", color="#778391", lw=1)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.22)
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("Aggiornamenti")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Achille · decoder coseno kNN36 con libreria TRAIN")
    figures.append(("02_DECODING", fig))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4), subplot_kw={"projection": "3d"})
    fig.subplots_adjust(left=.035, right=.82, bottom=.09, top=.88, wspace=.13, hspace=.22)
    for row, split in enumerate(("train", "test")):
        for col, (name, label) in enumerate(LABELS.items()):
            paper_embedding(axes[row, col], embeddings[name][split], strict[split])
            if row == 0:
                axes[row, col].set_title(label, color=COLORS[name])
        box = axes[row, 0].get_position()
        fig.text(.022, (box.y0+box.y1)/2, split.upper(), rotation=90, ha="center", va="center")
    fig.suptitle("Achille · embedding 3D con colori del comportamento reale", fontsize=16)
    paper_colorbars(fig)
    figures.append(("03_EMBEDDING_REALI", fig))

    fig = shuffle_embedding_plot(embeddings["hybrid_shuffle"]["train"], strict["train"], assigned,
                                 "Achille · stesso embedding dell’ibrido shuffle sul train")
    figures.append(("04_EMBEDDING_SHUFFLE", fig))

    final = [row for row in evaluations if row["updates"] == pilot.UPDATES]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    for ax, (metric, title) in zip(axes, (("sphere_occupancy_pct", "Celle occupate (%)"),
                                        ("near_antipodal_pct", "Coppie quasi antipodali (%)"),
                                        ("resultant_R", "Lunghezza risultante R"))):
        for i, row in enumerate(final):
            for shift, split, alpha in ((-.16, "train", 1), (.16, "test", .45)):
                ax.bar(i+shift, row[f"{split}_{metric}"], .30, color=COLORS[row["model"]], alpha=alpha,
                       label=split.upper() if i == 0 else None)
        ax.set_xticks(range(len(final)), [r["label"] for r in final], rotation=18)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(frameon=False)
    fig.suptitle("Achille · geometria degli embedding finali")
    figures.append(("05_GEOMETRIA", fig))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, metric, ylabel in zip(axes, METRICS, ("TEST · R² posizione", "TEST · balanced accuracy direzione")):
        for row in final:
            ax.scatter(row["training_seconds"], row[f"test_{metric}"], s=60, color=COLORS[row["model"]],
                       label=row["label"])
        ax.set(xlabel="Secondi di training effettivo", ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Achille · qualità e costo dei fit nuovi")
    figures.append(("06_QUALITA_COSTO", fig))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.3), sharey=True, layout="constrained")
    combined = final + references
    for ax, metric, xlabel in zip(axes, METRICS, ("R² posizione", "Balanced accuracy direzione")):
        for i, row in enumerate(combined):
            ax.scatter(row[f"test_{metric}"], i, color=COLORS.get(row["model"], "#8b9297"),
                       marker="o" if row["family"] == "new_soft" else "D", s=42)
        ax.set(xlabel=xlabel, yticks=range(len(combined)),
               yticklabels=[f"{r['label']} ({r['dimension']}D)" for r in combined])
        ax.grid(axis="x", alpha=.23)
    axes[0].invert_yaxis()
    fig.suptitle("Achille · stesso supporto TEST, fit storici in grigio")
    figures.append(("07_RIFERIMENTI_CEBRA_SOFT", fig))

    with PdfPages(output / "ACHILLE_SOFT_IBRIDA.pdf") as pdf:
        for name, fig in figures:
            save_png(fig, output / f"{name}.png")
            pdf.savefig(fig, dpi=200)
            plt.close(fig)


def report_behavior_only():
    from . import softclt_cebra_behavior_only as controls

    folder = controls.OUTPUT
    if read_json(folder / "STATE.json")["completed"] != len(controls.CONDITIONS):
        raise RuntimeError("Evaluate the behavior-only controls after both fits are finalized")
    torch.set_num_threads(2)
    data, strict = strict_splits()
    assigned = assigned_labels(data["train"], strict_shuffle=True)
    output = folder / "report"
    output.mkdir(exist_ok=True)
    joint_reference = pilot.OUTPUT / "k_32/time_only/training_history.csv"
    reference_stream = [r["reference_batch_sha256"] for r in read_history(joint_reference)]
    names = dict(behavior_only_real="Solo comportamento reale",
                 behavior_only_shuffle="Solo comportamento shuffle")
    rows = []
    for case in controls.CONDITIONS:
        source = folder / case
        manifest = read_json(source / "FIT_MANIFEST.json")
        history = read_history(source / "training_history.csv")
        if (manifest["updates"] != pilot.UPDATES or
                manifest["checkpoint_sha256"] != grid.sha256(source / "checkpoint.pt") or
                [r["reference_batch_sha256"] for r in history] != reference_stream):
            raise ValueError("Control checkpoint or reference stream mismatch")
        device = torch.device("cuda:0")
        model = grid.trial_soft.make_model("cnn", 120, 3, device)
        for step in pilot.MILESTONES:
            saved = pilot.previous.checkpoint_at(source / f"model_{step:04d}.pt")
            if saved["step"] != step:
                raise ValueError("Unexpected stored control milestone")
            model.load_state_dict(saved["model"])
            if step == pilot.UPDATES:
                terminal = pilot.previous.checkpoint_at(source / "checkpoint.pt")
                torch.testing.assert_close(saved["model"], terminal["model"], rtol=0, atol=0)
                del terminal
            embeddings = infer(model, strict, device)
            rows.append(dict(model=case, label=names[case], training_rows=6642, dimension=3, seed=42, fold=0,
                             **history_metrics(history, step, case, manifest), **evaluate(embeddings, strict, assigned)))
            if step == pilot.UPDATES:
                for split, embedding in embeddings.items():
                    metadata = {key: strict[split][key] for key in ("source_id", "trial_id", "time_id", "position", "direction")}
                    if split == "train" and case.endswith("shuffle"):
                        metadata.update(fit_position=assigned["position"], fit_direction=assigned["direction"])
                    grid.save_npz(source / f"{split}_embedding.npz", embedding=embedding, **metadata)
            print(f"Decoded {case} step {step}", flush=True)
    write_table(output / "MILESTONE_DECODING.csv", rows)
    write_table(output / "SOLO_COMPORTAMENTO.csv", [row for row in rows if row["updates"] == pilot.UPDATES])
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.3), sharex=True, layout="constrained")
    for j, (prefix, subtitle) in enumerate((("train", "TRAIN reale"), ("test", "TEST reale"),
                                            ("train_assigned", "TRAIN etichette permutate"))):
        for ax, metric, ylabel in zip(axes[:, j], METRICS, ("Posizione · R²", "Direzione · balanced accuracy")):
            for i, case in enumerate(controls.CONDITIONS):
                group = [row for row in rows if row["model"] == case]
                ax.plot([r["updates"] for r in group], [r[f"{prefix}_{metric}"] for r in group], marker="o",
                        ms=3, label=names[case], color=(REAL_COLOR, SHUFFLE_COLOR)[i])
            ax.axhline(0 if metric == METRICS[0] else .5, ls=":", color="#778391")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.22)
        axes[0, j].set_title(subtitle)
        axes[1, j].set_xlabel("Aggiornamenti")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Achille · un solo positivo da posizione e direzione")
    save_png(fig, output / "SOLO_COMPORTAMENTO_DECODING.png")
    plt.close(fig)
    with np.load(folder / "behavior_only_shuffle/train_embedding.npz", allow_pickle=False) as archive:
        fig = shuffle_embedding_plot(archive["embedding"], strict["train"], assigned,
                                     "Achille · solo comportamento shuffle sul train")
    save_png(fig, output / "SOLO_COMPORTAMENTO_EMBEDDING_SHUFFLE.png")
    plt.close(fig)
    print(output, flush=True)


def loss_blocks(folder):
    history = np.asarray([float(row["train_loss"]) for row in read_history(folder / "training_history.csv")])
    if len(history) != pilot.UPDATES or not np.isfinite(history).all():
        raise ValueError(f"Incomplete native loss history in {folder}")
    return history.reshape(-1, 100).mean(1)


def relative_loss(name, objective, real, shuffle):
    real_drop = real[0] - real[-1]
    shuffle_drop = shuffle[0] - shuffle[-1]
    real_pct = 100*real_drop/real[0]
    shuffle_pct = 100*shuffle_drop/shuffle[0]
    return dict(method=name, objective=objective, real_initial=real[0], real_final=real[-1],
                shuffle_initial=shuffle[0], shuffle_final=shuffle[-1], relative_drop_real_pct=real_pct,
                relative_drop_shuffle_pct=shuffle_pct,
                ratio_shuffle_over_real=shuffle_pct/real_pct if real_pct > 0 else "",
                ratio_absolute_drop_shuffle_over_real=shuffle_drop/real_drop if real_drop > 0 else "")


def compare_losses():
    output = pilot.OUTPUT / "k_32/report"
    output.mkdir(exist_ok=True)
    new = pilot.OUTPUT / "k_32"
    controls = pilot.OUTPUT / "behavior_only"
    cebra = grid.RAT_PARENT / "2c_cebra_continuous_trial_safe/fits/split/achilles/cebra_cnn"
    original = grid.OUTPUT / "achilles/position_direction/cnn"
    comparisons = (
        ("Ibrido nuovo", "Cross-entropy", new / "hybrid_real", new / "hybrid_shuffle"),
        ("Solo comportamento", "Cross-entropy", controls / "behavior_only_real", controls / "behavior_only_shuffle"),
        ("CEBRA-Behavior congiunto", "InfoNCE nativa", cebra / "position_direction", cebra / "position_direction_shuffled"),
        ("Soft originale congiunta", "Cross-entropy", original / "observed/embedding_0p5_target_0p1/seed_42",
         original / "shuffle/embedding_0p5_target_0p1/seed_42"),
    )
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), sharex=True, sharey="row", layout="constrained")
    rows, ratios = [], []
    for col, (name, objective, real, shuffle) in enumerate(comparisons):
        grouped = [loss_blocks(real), loss_blocks(shuffle)]
        ratios.append(relative_loss(name, objective, *grouped))
        for (role, folder, color), blocks in zip(
            (("Reale", real, REAL_COLOR), ("Shuffle", shuffle, SHUFFLE_COLOR)), grouped
        ):
            updates = np.arange(1, len(blocks)+1)*100
            axes[0, col].plot(updates, blocks, label=role, lw=1.7, color=color)
            axes[1, col].plot(updates, 100*(blocks[0]-blocks)/blocks[0], label=role, lw=1.7, color=color)
            rows.append(dict(
                method=name, native_objective=objective, labels=role, first100=blocks[0],
                mean_near_500=blocks[4], mean_near_2000=blocks[19], mean_near_5000=blocks[49],
                last100=blocks[-1], change_last_minus_first=blocks[-1]-blocks[0], source=str(folder),
            ))
        axes[0, col].set_title(f"{name}\n{objective}", fontsize=10.5)
        axes[1, col].set_xlabel("Aggiornamenti")
        for axis in axes[:, col]:
            axis.grid(alpha=.22)
    axes[0, 0].set_ylabel("Loss nativa media")
    axes[1, 0].set_ylabel("Calo rispetto ai primi 100 update (%)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Achille · andamento della loss reale e shuffle sul TRAIN\nMedie su blocchi di 100 aggiornamenti")
    save_png(fig, output / "08_CONFRONTO_LOSS_SHUFFLE.png")
    fig.savefig(output / "CONFRONTO_LOSS_SHUFFLE.pdf", dpi=200)
    plt.close(fig)
    write_table(output / "CONFRONTO_LOSS_SHUFFLE.csv", rows)
    for target, label in (("position", "CEBRA-Behavior Posizione"),
                          ("direction", "CEBRA-Behavior Direzione")):
        ratios.append(relative_loss(label, "InfoNCE nativa",
                                    loss_blocks(cebra / target), loss_blocks(cebra / f"{target}_shuffled")))
    write_table(output / "CALO_RELATIVO_LOSS.csv", ratios)


def replot_saved(k):
    folder = pilot.OUTPUT / f"k_{k:02d}"
    output = folder / "report"
    data, strict = strict_splits()
    assigned = assigned_labels(data["train"], strict_shuffle=True)
    numeric = {"updates", "dimension", "training_seconds"} | {
        f"{split}_{metric}" for split in ("train", "valid", "test", "train_assigned")
        for metric in METRICS + ("sphere_occupancy_pct", "near_antipodal_pct", "resultant_R")
    }

    def typed(table):
        return [{key: float(value) if key in numeric and value else value for key, value in row.items()}
                for row in read_history(table)]

    rows = typed(output / "MILESTONE_DECODING.csv")
    references = [r for r in typed(output / "RISULTATI_E_RIFERIMENTI.csv") if r["family"] == "historical"]
    histories, embeddings = {}, {}
    for name in LABELS:
        histories[name] = read_history(folder / name / "training_history.csv")
        embeddings[name] = {}
        for split in SPLITS:
            with np.load(folder / name / f"{split}_embedding.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["source_id"], strict[split]["source_id"])
                embeddings[name][split] = archive["embedding"]
    for row in rows + references:
        row["dimension"] = int(row["dimension"])
    plots(output, rows, references, embeddings, histories, strict, assigned)
    compare_losses()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", default=32, type=int, choices=pilot.KS)
    special = parser.add_mutually_exclusive_group()
    special.add_argument("--behavior-only", action="store_true")
    special.add_argument("--compare-loss", action="store_true")
    special.add_argument("--replot", action="store_true")
    args = parser.parse_args(argv)
    if args.behavior_only:
        report_behavior_only()
        return
    if args.compare_loss:
        compare_losses()
        return
    if args.replot:
        replot_saved(args.k)
        return
    folder = pilot.OUTPUT / f"k_{args.k:02d}"
    state = read_json(folder / "STATE.json")
    if state["completed"] != len(pilot.CONDITIONS):
        raise RuntimeError("Evaluate after all four fits are finalized")
    torch.set_num_threads(2)
    data, strict = strict_splits()
    assigned = assigned_labels(data["train"], strict_shuffle=True)
    report = folder / "report"
    report.mkdir(exist_ok=True)
    results, embedded, histories = evaluate_fits(folder, strict, assigned, torch.device("cuda:0"))
    references, notes = evaluate_references(strict, data["train"])
    write_table(report / "MILESTONE_DECODING.csv", results)
    write_table(report / "RISULTATI_E_RIFERIMENTI.csv", [r for r in results if r["updates"] == pilot.UPDATES]+references)
    thresholds = []
    for name in LABELS:
        for metric in METRICS:
            reached = next((r for r in results if r["model"] == name and r[f"valid_{metric}"] >= 0.8), None)
            thresholds.append(dict(model=name, split="valid", metric=metric, threshold=0.8,
                                   first_measured_update=reached["updates"] if reached else "",
                                   training_seconds=reached["training_seconds"] if reached else ""))
    write_table(report / "SOGLIE_VALIDAZIONE.csv", thresholds)
    grid.atomic_json(report / "RIFERIMENTI_PROVENIENZA.json", dict(
        references=notes, supports={split: len(rows["source_id"]) for split, rows in strict.items()},
        input_provenance={split: rows["provenance"] for split, rows in strict.items()},
        decoding="fixed cosine kNN36; TRAIN queries exclude own trial; VALID and TEST use only TRAIN library",
        milestones=list(pilot.MILESTONES), selection="fixed terminal model; no held-out tuning",
        CEBRA_additional_fits=0,
    ))
    plots(report, results, references, embedded, histories, strict, assigned)
    print(report, flush=True)


if __name__ == "__main__":
    main()
