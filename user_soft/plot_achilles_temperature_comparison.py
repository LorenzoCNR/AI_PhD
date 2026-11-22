"""Draw the saved Achilles TRAIN embeddings and the associated loss curves."""

from __future__ import annotations

import csv
import io
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .compare_achilles_temperature_to_cebra import (
    RESULTS, eligible_centers, native_history, read_archive,
)
from .temperature_grid_achilles_runner import ROOT


PLOTS = RESULTS / "grafici_train"
TARGETS = ("Position", "Direction", "Position+Direction")
CONDITIONS = ("Standard", "Shuffle")
MODELS = ("CEBRA", "Soft")
DIRECTIONS = {0: "#166b9a", 1: "#aa4e22"}
POSITION_CMAP = "viridis"
JOINT_CMAPS = {0: "Blues", 1: "Oranges"}
GEOMETRY_METRICS = (
    ("cap95_deg", 180.0, "Cap95 (°)"),
    ("sphere_occupancy_pct", 100.0, "Celle occupate (%)"),
    ("near_antipodal_pct", 100.0, "Coppie quasi antipodali (%)"),
)


def geometry_data(row, model):
    data = read_archive(ROOT / row[f"{model}_embedding"])
    if model == "Soft":
        return data, data["valid_mask"]
    n = len(data["source_id"])
    indices = eligible_centers(SimpleNamespace(
        neural=data["source_id"], trial_id=data["trial_id"], time_id=data["time_id"],
        session_id=np.zeros(n, dtype=int),
    ))
    mask = np.zeros(n, dtype=bool)
    mask[indices] = True
    return data, mask


def original_labels(data, model):
    prefix = "true_" if model == "CEBRA" else ""
    return data[f"{prefix}position"].ravel(), data[f"{prefix}direction"].ravel().astype(int)


def longitude_latitude(ax):
    t = np.linspace(0, 2 * np.pi, 241)
    for height in (-0.5, 0, 0.5):
        radius = np.sqrt(1 - height**2)
        ax.plot(radius * np.cos(t), radius * np.sin(t), np.full_like(t, height),
                color="#b5c1ca", lw=0.6, alpha=0.55, zorder=0)
    for azimuth in (0, np.pi / 3, 2 * np.pi / 3):
        ax.plot(np.sin(t) * np.cos(azimuth), np.sin(t) * np.sin(azimuth), np.cos(t),
                color="#b5c1ca", lw=0.6, alpha=0.55, zorder=0)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_box_aspect((1, 1, 1), zoom=1.14)
    ax.set_proj_type("ortho")
    ax.view_init(elev=22, azim=-55)
    ax.set_axis_off()


def draw_embedding(ax, z, position, direction, target, position_range):
    longitude_latitude(ax)
    if target == "Position":
        colors = plt.colormaps[POSITION_CMAP](position_range(position))
    elif target == "Direction":
        colors = [DIRECTIONS[value] for value in direction]
    else:
        relative_position = 0.35 + 0.6 * position_range(position)
        colors = np.empty((len(z), 4))
        for value, cmap in JOINT_CMAPS.items():
            keep = direction == value
            colors[keep] = plt.colormaps[cmap](relative_position[keep])
    ax.scatter(*z.T, c=colors, s=3.6, alpha=0.52, edgecolors="none",
               depthshade=False, rasterized=True, zorder=2)


def add_embedding_legend(fig, position_range):
    footer_shift = 0.037 if fig.get_figheight() < 5 else 0
    pos_ax = fig.add_axes([0.085, 0.065 + footer_shift, 0.19, 0.016])
    fig.colorbar(plt.cm.ScalarMappable(norm=position_range, cmap=POSITION_CMAP),
                 cax=pos_ax, orientation="horizontal", label="Posizione (m)")
    fig.legend(handles=[
        Line2D([], [], color=color, marker="o", linestyle="none", label=f"Direzione {value}")
        for value, color in DIRECTIONS.items()
    ], loc="lower center", bbox_to_anchor=(0.5, 0.057 + footer_shift), ncols=2, frameon=False)
    cmap_axis = fig.add_axes([0.775, 0.047 + footer_shift, 0.15, 0.048])
    gradients = np.linspace(0.35, 0.95, 96)
    cmap_axis.imshow(
        np.stack([plt.colormaps[cmap](gradients) for cmap in JOINT_CMAPS.values()]),
        aspect="auto",
    )
    cmap_axis.set(xticks=[], yticks=[0, 1], yticklabels=["Dir. 0", "Dir. 1"])
    cmap_axis.tick_params(axis="y", length=0, labelsize=9)
    cmap_axis.set_xlabel("Posizione crescente →", fontsize=9)
    for spine in cmap_axis.spines.values():
        spine.set_visible(False)


def draw_embeddings(selection, model):
    fig, axes = plt.subplots(
        2, 3, figsize=(12.6, 8.6), subplot_kw={"projection": "3d"},
    )
    model_title = "CEBRA CNN" if model == "CEBRA" else "Soft · geometria più vicina a CEBRA"
    fig.suptitle(f"Achille  |  {model_title}", y=0.976, fontsize=17,
                 fontweight="bold", color="#172836")
    fig.text(0.5, 0.925, "Train · 6.642 bin interni ai trial · colori del comportamento vero",
             ha="center", color="#425765", fontsize=10)
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.135, top=0.808, wspace=0.10, hspace=0.38)
    for row_index, condition in enumerate(CONDITIONS):
        for col, target in enumerate(TARGETS):
            row = selection[(target, condition)]
            data, mask = geometry_data(row, model)
            pos, direction = original_labels(data, model)
            position_range = Normalize(vmin=float(pos.min()), vmax=float(pos.max()), clip=True)
            axis = axes[row_index, col]
            draw_embedding(axis, data["embedding_unit"][mask], pos[mask], direction[mask],
                           target, position_range)
            cap, occupancy, antipodal = (
                float(row[f"{model}_{key}"]) for key, _, _ in GEOMETRY_METRICS
            )
            subtitle = f"Cap95 {cap:.1f}°  ·  Occupazione {occupancy:.1f}%  ·  Antipodi {antipodal:.1f}%"
            if row_index == 0:
                heading = target
                if model == "Soft":
                    heading += (f" · {row['Soft_encoder']} · "
                                f"τ {row['Soft_training_embedding_tau']} / {row['Soft_training_target_tau']}")
                subtitle = f"{heading}\n{subtitle}"
            axis.set_title(subtitle, fontsize=10, pad=0, linespacing=1.4)
        bounds = axes[row_index, 0].get_position()
        fig.text(0.085, bounds.y0 + bounds.height / 2, condition, ha="center", va="center",
                 rotation=90, fontsize=11, fontweight="bold", color="#425765")
    add_embedding_legend(fig, position_range)
    return fig


def draw_geometry_summary(selection):
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.0), sharey=True)
    fig.suptitle("Achille  |  Geometria sul train", y=0.977, fontsize=17,
                 fontweight="bold", color="#172836")
    fig.text(0.5, 0.93,
             "Soft selezionata nello standard minimizzando la distanza da CEBRA sulle tre metriche",
             ha="center", fontsize=10.5, color="#425765")
    fig.subplots_adjust(left=0.145, right=0.975, top=0.84, bottom=0.14, wspace=0.28, hspace=0.57)
    colors = {"CEBRA": "#4b6170", "Soft": "#007d85"}
    for row_index, target in enumerate(TARGETS):
        for col, (key, scale, label) in enumerate(GEOMETRY_METRICS):
            axis = axes[row_index, col]
            baseline = selection[(target, "Standard")]
            shuffled = selection[(target, "Shuffle")]
            xpos = (0, 1)
            for index, row in enumerate((baseline, shuffled)):
                values = [float(row[f"{model}_{key}"]) for model in MODELS]
                axis.plot(values, [xpos[index]] * 2, color="#b7c2c8", lw=2, zorder=1)
                for model, value, marker, offset in zip(MODELS, values, ("s", "o"), (-0.08, 0.08)):
                    axis.scatter(value, xpos[index] + offset, s=40, marker=marker,
                                 color=colors[model], zorder=2)
            limit = scale if key != "near_antipodal_pct" else 55
            axis.set(xlim=(-0.02 * limit, 1.02 * limit), ylim=(1.4, -0.4))
            axis.set_yticks(xpos, ["Standard", "Shuffle"])
            axis.grid(axis="x", alpha=0.25)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.tick_params(axis="y", length=0)
            axis.xaxis.set_major_locator(MaxNLocator(5))
            if row_index == 0:
                axis.set_title(label, fontsize=11, fontweight="bold", pad=10)
            if col == 0:
                axis.set_ylabel(target, fontsize=10, fontweight="bold", labelpad=13)
    fig.legend(handles=[
        Line2D([], [], color=colors[model], marker=marker, linestyle="none", label=model)
        for model, marker in zip(MODELS, ("s", "o"))
    ], loc="lower center", bbox_to_anchor=(0.5, 0.035), ncols=2, frameon=False)
    return fig


def draw_losses(selection):
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.5), sharex=True)
    fig.suptitle("Achille  |  Evoluzione della loss sul train", y=0.978, fontsize=17,
                 fontweight="bold", color="#172836")
    fig.text(0.5, 0.935, "Media su blocchi di 100 update · ciascun obiettivo ha la propria scala",
             ha="center", fontsize=10.5, color="#425765")
    fig.subplots_adjust(left=0.084, right=0.982, top=0.853, bottom=0.103, wspace=0.34, hspace=0.44)
    histories = {}
    for row_index, target in enumerate(TARGETS):
        for col, (model, condition) in enumerate(
            (model, condition) for model in MODELS for condition in CONDITIONS
        ):
            row = selection[(target, condition)]
            folder = (ROOT / row[f"{model}_embedding"]).parent
            if folder not in histories:
                histories[folder] = native_history(folder).reshape(-1, 100).mean(axis=1)
            history = histories[folder]
            steps = np.arange(1, len(history) + 1) * 100
            ax = axes[row_index, col]
            color = "#17708c" if condition == "Standard" else "#a74923"
            ax.plot(steps, history, lw=1.75, color=color)
            ax.grid(axis="y", alpha=0.23)
            ax.spines[["top", "right"]].set_visible(False)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelsize=9)
            if row_index == 0:
                objective = "InfoNCE" if model == "CEBRA" else "cross-entropy"
                ax.set_title(f"{model} · {condition}\n{objective}", fontsize=11, fontweight="bold", pad=9)
            if col == 0:
                ax.set_ylabel(target, fontsize=10, fontweight="bold")
            if model == "Soft":
                ax.text(0.98, 0.96, f"{row['Soft_encoder']} · "
                        f"τ {row['Soft_training_embedding_tau']} / {row['Soft_training_target_tau']}",
                        transform=ax.transAxes, va="top", ha="right", fontsize=8, color="#425765",
                        bbox=dict(facecolor="white", alpha=0.88, linewidth=0, pad=2))
            if row_index == 2:
                ax.set_xlabel("Update", fontsize=10)
    return fig


def save_png(fig, path):
    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=180)
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_bytes(buffer.getvalue())
    temporary_path.replace(path)


def geometry_distance(row):
    return sum((float(row[f"Soft_minus_CEBRA_{key}"]) / scale) ** 2
               for key, scale, _ in GEOMETRY_METRICS) ** 0.5


def main():
    with (RESULTS / "ACHILLES_SOFT_VS_CEBRA_TEMPERATURE_COMPARISON.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["split"] == "train" and row["support"] == "strict_trial_interior"]
    selection = {}
    for target in TARGETS:
        standard, shuffle = (
            [row for row in rows if (row["target"], row["training_labels"]) == (target, condition)]
            for condition in CONDITIONS
        )
        if len(standard) != 18 or len(shuffle) != 18:
            raise ValueError(f"Incomplete temperature grid: {target}")
        winner = min(standard, key=geometry_distance)
        setting_keys = ("Soft_encoder", "Soft_training_embedding_tau", "Soft_training_target_tau")
        matched = next(row for row in shuffle if all(row[key] == winner[key] for key in setting_keys))
        selection[(target, "Standard")] = winner
        selection[(target, "Shuffle")] = matched
        print(target, *(winner[key] for key in setting_keys),
              f"standard geometry distance = {geometry_distance(winner):.4f}", sep=" | ")

    PLOTS.mkdir(parents=True, exist_ok=True)
    pdf_path = PLOTS / "ACHILLE_CONFRONTO_TRAIN.pdf"
    temporary_pdf = pdf_path.with_suffix(".tmp")
    with PdfPages(temporary_pdf) as pdf:
        figures = (
            ("01_CEBRA_TRAIN_STANDARD_E_SHUFFLE.png", lambda: draw_embeddings(selection, "CEBRA")),
            ("02_SOFT_TRAIN_STANDARD_E_SHUFFLE.png", lambda: draw_embeddings(selection, "Soft")),
            ("03_GEOMETRIA_SOFT_E_CEBRA.png", lambda: draw_geometry_summary(selection)),
            ("04_LOSS_TRAIN_SOFT_E_CEBRA.png", lambda: draw_losses(selection)),
        )
        for name, draw in figures:
            fig = draw()
            save_png(fig, PLOTS / name)
            pdf.savefig(fig, dpi=180)
            plt.close(fig)
    temporary_pdf.replace(pdf_path)


if __name__ == "__main__":
    main()
