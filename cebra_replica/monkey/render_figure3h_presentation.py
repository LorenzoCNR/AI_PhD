"""Cosmetic refresh of the saved Figure 3H plots; no fits or scores are rerun."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


PROJECT = Path(__file__).resolve().parents[2]
PANEL = PROJECT / "results/figura_3/h"
OUT = PANEL / "plot"
SCORES = PANEL / "metriche/Figure_3h_seed_scores.csv"
SUMMARY = PANEL / "metriche/Figure_3h_median_iqr.csv"
MAIN_PROVENANCE = PANEL / "provenienza/PROVENANCE.json"
DOTS_PROVENANCE = PANEL / "provenienza/Figure_3h_model_dots_PROVENANCE.json"

MODELS = ("CEBRA offset10-model", "Soft Stable CNN", "Soft Stable Transformer")
DISPLAY_MODELS = ("CEBRA offset10-model", "Soft CNN", "Soft Transformer")
TASKS = ("position", "direction", "ap")
DIMS = (3, 4, 8, 16, 32)
SOFT_RED = "#C62828"
GRAY, ORANGE = "#60656b", "#e88525"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def color_soft_ticklabels(axis) -> None:
    for label in axis.get_yticklabels():
        if label.get_text().startswith("Soft "):
            label.set_color(SOFT_RED)


def save(fig, stem: str) -> None:
    for extension in ("png", "pdf"):
        path = OUT / f"{stem}.{extension}"
        temp = path.with_stem(f".{path.stem}.rendering")
        try:
            fig.savefig(temp, dpi=300, bbox_inches="tight", facecolor="white")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    plt.close(fig)


def render_matrix(summary: list[dict[str, str]]) -> None:
    panel_titles = {
        "position": "Position R² (X,Y)",
        "direction": "Direction accuracy",
        "ap": "Active / passive accuracy",
    }
    values = {
        (row["model"], row["task"], int(row["dimension"])): float(row["median_test_score_pct"])
        for row in summary
    }
    plt.rcParams.update({"font.size": 12, "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.2), sharey=True, constrained_layout=False)
    image = None
    for axis, task in zip(axes, TASKS):
        matrix = np.asarray([[values[(model, task, dimension)] for dimension in DIMS] for model in MODELS])
        image = axis.imshow(matrix, cmap="viridis", vmin=50, vmax=90, aspect="auto")
        axis.set_title(panel_titles[task], fontsize=17, pad=14)
        axis.set_xticks(range(len(DIMS)), [str(dimension) for dimension in DIMS])
        axis.set_yticks(range(len(MODELS)))
        if axis is axes[0]:
            axis.set_yticklabels(list(DISPLAY_MODELS))
        else:
            axis.tick_params(axis="y", labelleft=False)
        axis.tick_params(axis="both", labelsize=12)
        for row_index in range(len(MODELS)):
            for column_index in range(len(DIMS)):
                value = matrix[row_index, column_index]
                color = "white" if value < 67 else "black"
                axis.text(column_index, row_index, f"{value:.1f}", ha="center", va="center",
                          fontsize=12, fontweight="bold", color=color)
        axis.set_xticks(np.arange(-0.5, len(DIMS), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(MODELS), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.5)
        axis.tick_params(which="minor", bottom=False, left=False)
    color_soft_ticklabels(axes[0])

    fig.suptitle(
        "Held-out decoding by model and embedding dimension\n"
        "Cell: median across five seeds (42–46); seed-level scores and IQR in the CSV",
        fontsize=17,
        y=0.98,
    )
    colorbar_axis = fig.add_axes([0.94, 0.2, 0.018, 0.62])
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Median held-out test score (%)", fontsize=12)
    fig.text(
        0.5,
        0.015,
        "Active/Passive is decoded from Position X,Y-trained embeddings. Position/Direction test rows differ slightly: "
        "CEBRA=15,600, Soft=15,366 (window-boundary mask). Seed-level scores and IQR are in the CSV.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.23, right=0.91, top=0.85, bottom=0.12, wspace=0.22)
    save(fig, "Figure_3h_models_by_dimension")


def render_dots(scores: list[dict[str, str]], tasks=TASKS,
                stem="Figure_3h_model_dots") -> None:
    titles = {
        "position": "Position R² (X,Y) — active trials",
        "direction": "Direction accuracy — active trials",
        "ap": "Active/passive accuracy — mixed trials",
    }
    standalone = len(tasks) == 1
    fig, axes = plt.subplots(1, len(tasks), figsize=(7.3 if standalone else 15, 7.1),
                             sharey=True, squeeze=False)
    axes = axes[0]
    model_y = {(model, dim): i * (len(DIMS) + 1) + j
               for i, model in enumerate(MODELS) for j, dim in enumerate(DIMS)}
    seed_jitter = np.linspace(-.16, .16, 5)
    labels = [f"{name} · {dim}D" for name in DISPLAY_MODELS for dim in DIMS]
    all_values = [float(row["score_pct"]) for row in scores]
    limits = (min(50., min(all_values) - 1), max(90., max(all_values) + 1))

    for axis, task in zip(axes, tasks):
        task_rows = [row for row in scores if row["task"] == task]
        for model in MODELS:
            for dimension in DIMS:
                cell = [row for row in task_rows
                        if row["model"] == model and int(row["dimension"]) == dimension]
                cell.sort(key=lambda row: int(row["seed"]))
                if [int(row["seed"]) for row in cell] != list(range(42, 47)):
                    raise ValueError(f"Expected five seed rows for {model}/{task}/{dimension}; got {len(cell)}")
                values = np.asarray([float(row["score_pct"]) for row in cell], dtype=float)
                y = model_y[model, dimension]
                axis.scatter(values, y + seed_jitter, s=20, facecolors="none",
                             edgecolors=GRAY, linewidths=.8, alpha=.85, zorder=3)
                axis.scatter(np.median(values), y, marker="|", s=145, color=ORANGE,
                             linewidths=1.4, zorder=4)

        axis.set_title(titles[task], fontsize=13, pad=12)
        axis.set_xlim(*limits)
        axis.set_ylim(max(model_y.values()) + .48, -.52)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axis.grid(axis="x", color="#dfe2e5", alpha=.75, linewidth=.7)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, pad=6)

    axes[0].set_yticks(list(model_y.values()), labels, fontsize=9.5)
    color_soft_ticklabels(axes[0])
    for axis in axes[1:]:
        axis.tick_params(axis="y", labelleft=False)

    legend_handles = [
        Line2D([], [], marker="o", color=GRAY, markerfacecolor="none",
               linestyle="none", label="Individual run"),
        Line2D([], [], marker="|", color=ORANGE, linestyle="none",
               markersize=13, label="Median"),
    ]
    if not standalone:
        fig.suptitle("Held-out decoding", fontsize=16, y=.95)
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.57, .018))
    fig.subplots_adjust(left=.31 if standalone else .21, right=.98,
                        top=.92 if standalone else .84, bottom=.13, wspace=.14)
    save(fig, stem)


def update_provenance() -> None:
    main = json.loads(MAIN_PROVENANCE.read_text(encoding="utf-8"))
    main["presentation_update_2026_11_26"] = {
        "scope": "Figure 3H plot presentation only",
        "x_axis_titles_removed": True,
        "soft_method_labels": "displayed as Soft CNN and Soft Transformer; stored model IDs and data unchanged",
        "training_or_decoder_refit_performed": False,
        "source_data_unchanged": True,
        "renderer": str(Path(__file__).resolve().relative_to(PROJECT)).replace("\\", "/"),
        "renderer_sha256": sha256(Path(__file__).resolve()),
    }
    main["plot_output_sha256"] = {
        name: sha256(OUT / name)
        for name in (
            "Figure_3h_models_by_dimension.png",
            "Figure_3h_models_by_dimension.pdf",
        )
    }
    MAIN_PROVENANCE.write_text(json.dumps(main, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    dots = json.loads(DOTS_PROVENANCE.read_text(encoding="utf-8"))
    dots["presentation_update_2026_11_26"] = main["presentation_update_2026_11_26"]
    dots["source_csv"] = {"path": SCORES.relative_to(PROJECT).as_posix(), "sha256": sha256(SCORES)}
    dots["encoding"] = "One row per model and dimension; gray dots are seeds; orange lines are medians"
    paths = [OUT / f"Figure_3h_model_dots.{ext}" for ext in ("png", "pdf")]
    dots["outputs"] = [{"path": path.relative_to(PROJECT).as_posix(), "sha256": sha256(path)}
                       for path in paths]
    DOTS_PROVENANCE.write_text(json.dumps(dots, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(separate: bool = False) -> None:
    for path in (SCORES, SUMMARY, MAIN_PROVENANCE, DOTS_PROVENANCE):
        if not path.is_file():
            raise FileNotFoundError(path)
    scores = load_csv(SCORES)
    summary = load_csv(SUMMARY)
    if len(scores) != 225 or len(summary) != 45:
        raise ValueError(f"Unexpected Figure 3H inputs: {len(scores)} scores, {len(summary)} summary cells")
    if separate:
        stems = ("Figure_3h_Position", "Figure_3h_Direction", "Figure_3h_Active_Passive")
        for task, stem in zip(TASKS, stems):
            render_dots(scores, (task,), stem)
        dots = json.loads(DOTS_PROVENANCE.read_text(encoding="utf-8"))
        files = [OUT / f"{stem}.{ext}" for stem in stems for ext in ("png", "pdf")]
        dots["separate_outputs"] = {
            path.relative_to(PROJECT).as_posix(): sha256(path) for path in files
        }
        DOTS_PROVENANCE.write_text(json.dumps(dots, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
        print("Exported separate Position, Direction, and Active/Passive plots.")
        return
    render_matrix(summary)
    render_dots(scores)
    update_provenance()
    print("Updated Figure 3H PNG/PDF presentation only; saved score CSVs and fit artifacts unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--separate", action="store_true")
    main(separate=parser.parse_args().separate)
