"""Plot the saved Achilles Soft comparison on TRAIN."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

from .achilles_neural_shuffle import OUTPUT as RESULTS
from .plot_achilles_temperature_comparison import (
    ROOT, RESULTS as TEMPERATURE, add_embedding_legend, draw_embedding, native_history,
    read_archive, save_png,
)


TARGETS = {"position": "Posizione", "direction": "Direzione",
           "position_direction": "Posizione + direzione"}
EMBEDDING_TARGETS = dict(zip(TARGETS, ("Position", "Direction", "Position+Direction")))
CONDITIONS = {"standard": "Standard", "label_shuffle": "Shuffle delle etichette",
              "neural_shuffle": "Shuffle delle finestre"}
COLORS = dict(zip(CONDITIONS, ("#344d65", "#b45f28", "#00786e")))
STYLES = dict(zip(CONDITIONS, ("solid", "dashed", "dashdot")))
INK = "#172c3b"
SECONDARY = "#425866"
SETTINGS = "Soft CNN 3D · Achille · seed 42 · temperature embedding 0,5 e target 0,1"
SUPPORT = "Train · 6.642 finestre interne ai trial"


def load_rows():
    with (RESULTS / "TRAIN_COMPARISON.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(row["target"], row["condition"]): row for row in rows}
    expected = {(target, condition) for target in TARGETS for condition in CONDITIONS}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise ValueError("Expected three conditions for each of the three targets")
    for row in rows:
        if (row["train_rows"], row["seed"], row["embedding_tau"], row["target_tau"]) != (
            "6642", "42", "0.5", "0.1"
        ):
            raise ValueError("The compared runs do not share the expected settings")
    return indexed


def load_embeddings(rows):
    reference = read_archive(ROOT / rows["position", "standard"]["folder"] / "train_embedding.npz")
    keep = reference["valid_mask"]
    if np.count_nonzero(keep) != 6642:
        raise ValueError("Unexpected TRAIN support")
    original = {key: reference[key].ravel() for key in ("position", "direction")}
    embeddings = {}
    for (target, condition), row in rows.items():
        data = read_archive(ROOT / row["folder"] / "train_embedding.npz")
        for key in ("source_id", "trial_id", "time_id", "position", "direction", "valid_mask"):
            np.testing.assert_array_equal(data[key], reference[key], err_msg=f"{key}: {row['folder']}")
        fit_labels = original.copy()
        keys = ("position", "direction") if target == "position_direction" else (target,)
        if condition == "label_shuffle":
            mapping = read_archive(TEMPERATURE / "shared" / f"{target}_TRAIN_PERMUTATION.npz")
            np.testing.assert_array_equal(mapping["recipient_source_id"], reference["source_id"])
            for key in keys:
                fit_labels[key] = original[key][mapping["permutation"]]
        elif condition == "neural_shuffle":
            for key in keys:
                fit_labels[key] = data[f"fit_{key}"].ravel()
        embeddings[target, condition] = (data["embedding_unit"][keep], fit_labels)
    return embeddings, original, keep


def title(fig, heading, subtitle):
    fig.suptitle(heading, y=.977, fontsize=20, fontweight="bold", color=INK)
    fig.text(.5, .874 if fig.get_figheight() < 6 else .920, subtitle,
             ha="center", color=SECONDARY, fontsize=11)


def format_number(value, places=1):
    return f"{float(value):.{places}f}".replace(".", ",")


def plot_embeddings(rows, data, original, keep, show_fit_labels):
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), subplot_kw={"projection": "3d"})
    heading = ("Embedding 3D · colori delle etichette usate nel fit" if show_fit_labels
               else "Embedding 3D · colori del comportamento reale")
    title(fig, heading, f"{SUPPORT}  |  {SETTINGS}")
    fig.subplots_adjust(left=.145, right=.97, top=.855, bottom=.13, wspace=.09, hspace=.19)
    position_range = Normalize(vmin=float(original["position"].min()),
                               vmax=float(original["position"].max()), clip=True)
    for i, (target, target_label) in enumerate(TARGETS.items()):
        for j, (condition, condition_label) in enumerate(CONDITIONS.items()):
            ax = axes[i, j]
            embedding, fit_labels = data[target, condition]
            labels = fit_labels if show_fit_labels else original
            draw_embedding(ax, embedding, labels["position"][keep], labels["direction"][keep],
                           EMBEDDING_TARGETS[target], position_range)
            if i == 0:
                ax.set_title(condition_label, y=1.075, fontsize=12, fontweight="bold",
                             color=COLORS[condition])
            if not show_fit_labels:
                occupancy = format_number(rows[target, condition]["sphere_occupancy_pct"])
                ax.text2D(.5, -.035, f"Celle occupate {occupancy}%", transform=ax.transAxes,
                          ha="center", fontsize=9, color=SECONDARY)
        bounds = axes[i, 0].get_position()
        fig.text(.121, bounds.y0 + bounds.height / 2,
                 target_label.replace(" + ", "\n+ "), ha="right", va="center",
                 fontsize=11, fontweight="bold", color=INK)
    add_embedding_legend(fig, position_range)
    return fig


def clean_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#c9d3da", alpha=.75, linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY, labelsize=9)


def condition_legend(fig):
    handles = [Line2D([], [], color=COLORS[condition], linestyle=STYLES[condition],
                      lw=2.5, label=CONDITIONS[condition]) for condition in CONDITIONS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .006), fontsize=10)


def plot_geometry(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    title(fig, "Geometria degli embedding sul train", f"{SUPPORT}  |  {SETTINGS}")
    fig.subplots_adjust(left=.062, right=.982, top=.77, bottom=.20, wspace=.26)
    metrics = (("sphere_occupancy_pct", "Celle della sfera occupate", "%", 37),
               ("near_antipodal_pct", "Coppie quasi antipodali", "%", 61),
               ("cap95_deg", "Raggio al 95% dalla direzione media", "°", 205))
    positions = np.arange(len(TARGETS))
    width = .255
    for ax, (metric, heading, unit, ymax) in zip(axes, metrics):
        for index, condition in enumerate(CONDITIONS):
            values = [float(rows[target, condition][metric]) for target in TARGETS]
            bars = ax.bar(positions + (index - 1) * width, values, width * .94,
                          color=COLORS[condition])
            ax.bar_label(bars, labels=[format_number(value) + unit for value in values],
                         padding=3, fontsize=7.5, color=INK)
        ax.set_title(heading, fontsize=12, color=INK, fontweight="bold")
        ax.set_ylim(0, ymax)
        ax.set_xticks(positions, [label.replace(" + ", "\n+ ") for label in TARGETS.values()])
        clean_axis(ax)
    condition_legend(fig)
    return fig


def plot_readout(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    title(fig, "Quanto sono leggibili le etichette sul train",
          "kNN coseno, k = 36 · confronto fra etichette reali e usate durante l’addestramento")
    fig.subplots_adjust(left=.095, right=.975, top=.82, bottom=.11, wspace=.25, hspace=.52)
    cases = (("position", "position"), ("direction", "direction"),
             ("position_direction", "position"), ("position_direction", "direction"))
    for ax, (target, metric) in zip(axes.flat, cases):
        is_position = metric == "position"
        prefix = "position_r2" if is_position else "direction_balanced_accuracy"
        scale = 1 if is_position else 100
        for i, condition in enumerate(CONDITIONS):
            row = rows[target, condition]
            real = float(row[f"{prefix}_original"]) * scale
            fitted = float(row[f"{prefix}_fit_labels"]) * scale
            ax.plot([i - .07, i + .07], [real, fitted], color=COLORS[condition], alpha=.45)
            ax.scatter(i - .07, real, color=COLORS[condition], s=36, zorder=3)
            ax.scatter(i + .07, fitted, color=COLORS[condition], marker="D", s=34, zorder=3)
        ax.axhline(0 if is_position else 50, ls=":", color=SECONDARY, alpha=.75)
        heading = TARGETS[target]
        if target == "position_direction":
            heading += f"  |  lettura: {TARGETS[metric].lower()}"
        ax.set_title(heading, fontsize=11, fontweight="bold", color=INK)
        ax.set_ylabel(r"$R^2$" if is_position else "Accuratezza bilanciata (%)")
        ax.set_xlim(-.35, 2.35)
        ax.set_ylim((-.12, 1.12) if is_position else (45, 106))
        ax.set_xticks(range(3), ("Standard", "Shuffle\netichette", "Shuffle\nfinestre"))
        clean_axis(ax)
    handles = [Line2D([], [], color=SECONDARY, marker=marker, linestyle="none", label=label)
               for marker, label in (("o", "Etichette reali"), ("D", "Etichette del fit"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=2, frameon=False)
    return fig


def plot_loss(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.3), sharex=True, sharey=True)
    title(fig, "Evoluzione della loss sul train",
          "Achille · Soft CNN 3D · cross-entropy media su blocchi di 100 aggiornamenti")
    fig.subplots_adjust(left=.075, right=.982, top=.77, bottom=.23, wspace=.16)
    for target, ax in zip(TARGETS, axes):
        for condition in CONDITIONS:
            row = rows[target, condition]
            history = native_history(ROOT / row["folder"])
            means = history.reshape(-1, 100).mean(axis=1)
            np.testing.assert_allclose(means[-1], float(row["loss_last100_mean"]), rtol=1e-7)
            ax.plot(np.arange(1, len(means) + 1) * 100, means, color=COLORS[condition],
                    linestyle=STYLES[condition], lw=2)
        ax.set_title(TARGETS[target], color=INK, fontsize=12, fontweight="bold")
        ax.set_xlabel("Aggiornamenti")
        ax.set_xticks(np.arange(0, 10001, 2500))
        clean_axis(ax)
    axes[0].set_ylabel("Loss")
    condition_legend(fig)
    return fig


def main():
    rows = load_rows()
    data, original, keep = load_embeddings(rows)
    output = RESULTS / "grafici_train"
    output.mkdir(exist_ok=True)
    pdf = output / "ACHILLE_SHUFFLE_FINESTRE_TRAIN.pdf"
    temp_pdf = pdf.with_suffix(".tmp")
    pages = (
        ("01_EMBEDDING_COLORI_REALI", lambda: plot_embeddings(rows, data, original, keep, False)),
        ("02_EMBEDDING_COLORI_DEL_FIT", lambda: plot_embeddings(rows, data, original, keep, True)),
        ("03_GEOMETRIA", lambda: plot_geometry(rows)),
        ("04_LEGGIBILITA_ETICHETTE", lambda: plot_readout(rows)),
        ("05_EVOLUZIONE_LOSS", lambda: plot_loss(rows)),
    )
    with PdfPages(temp_pdf) as document:
        for name, draw in pages:
            fig = draw()
            save_png(fig, output / f"{name}.png")
            document.savefig(fig, dpi=220)
            plt.close(fig)
    temp_pdf.replace(pdf)
    print(pdf)


if __name__ == "__main__":
    main()
