"""Render the rat comparisons from the completed reduced sampling campaign."""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .run_fig1e_ed4_reduced import FIG1E_STEMS, OUT, RATS, ROOT, SEEDS, render_statistics, save_plot, sha256


STATS = OUT / "statistics"
FIG2D = ROOT / "results/figura_2/fig2d/output"
BASELINE = FIG2D / "metriche/from_fig1e_ext4_10seed/run_001/decoding_points.csv"
BASE_LABELS = {
    "CEBRA behavior (position + direction)": "CEBRA – Position + Direction",
    "CEBRA time": "CEBRA – Time",
    "CEBRA time + position + direction": "CEBRA – Time + Position + Direction",
    "conv-piVAE q(z|x)": "conv-piVAE – q(z|x)",
    "UMAP": "UMAP",
    "t-SNE": "t-SNE",
    "PCA": "PCA",
}
SOFT_LABELS = {}
for arch, display in (("cnn", "CNN"), ("transformer", "Transformer")):
    SOFT_LABELS[f"Soft {arch} Time sampling ridotto"] = f"Soft {display} – Time"
    SOFT_LABELS[f"Soft {arch} Time + Position + Direction sampling ridotto"] = (
        f"Soft {display} – Time + Position + Direction"
    )
SOFT_LABELS.update({
    "Soft cnn direction_position": "Soft CNN – Position + Direction",
    "Soft transformer direction_position": "Soft Transformer – Position + Direction",
})
LABELS = {**BASE_LABELS, **SOFT_LABELS}
CONSISTENCY_LABELS = {
    **{method: label for method, label in BASE_LABELS.items() if method != "PCA"},
    "conv-piVAE q(z|x,u)": "conv-piVAE – q(z|x,u)",
    "PCA": "PCA",
    **SOFT_LABELS,
}
PANELS = (
    ("test_total_r2", "Decoding: Position + Direction", "R² (%)"),
    ("test_position_error_cm", "Decoding: Median absolute position error", "cm"),
)


def decoding_points() -> pd.DataFrame:
    folds = pd.read_csv(STATS / "heldout_decoding.csv")
    expected = {
        (method, rat, seed, fold)
        for method in SOFT_LABELS if method.endswith("sampling ridotto")
        for rat in RATS for seed in SEEDS for fold in range(3)
    }
    found = list(folds[["method", "rat", "seed", "fold"]].itertuples(index=False, name=None))
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("Incomplete or duplicated decoding rows in the reduced campaign")
    folds["test_total_r2"] = folds["joint_r2"] * 100
    folds["test_position_error_cm"] = folds["position_error_cm"]
    keys = ["method", "rat", "seed"]
    metrics = [panel[0] for panel in PANELS]
    reduced = folds.groupby(keys, as_index=False)[metrics].mean().melt(
        id_vars=keys, var_name="metric", value_name="value"
    )
    reduced["n_folds"] = 3
    baseline = pd.read_csv(BASELINE)
    baseline = baseline.loc[
        (baseline["dataset"] == "local") & baseline["method"].isin(LABELS),
        reduced.columns,
    ]
    points = pd.concat([baseline, reduced], ignore_index=True)
    if (points.duplicated(["method", "rat", "seed", "metric"]).any()
            or not np.isfinite(points["value"]).all() or not points["n_folds"].eq(3).all()):
        raise ValueError("Invalid decoding seed points")
    return points


def render_decoding(points: pd.DataFrame, rat: str) -> None:
    subset = points[points["rat"] == rat]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.8), sharey=True)
    fig.subplots_adjust(left=.32, right=.98, top=.85, bottom=.17, wspace=.16)
    coverage = {}
    for ax, (metric, title, unit) in zip(axes, PANELS):
        for idx, method in enumerate(LABELS):
            group = subset.loc[(subset["method"] == method) & (subset["metric"] == metric)]
            values = group.sort_values("seed")["value"].to_numpy()
            if len(values) != (1 if method == "PCA" else len(SEEDS)):
                raise ValueError(f"Unexpected seed count for {rat} / {method} / {metric}")
            jitter = np.linspace(-.17, .17, len(values)) if len(values) > 1 else np.zeros(1)
            ax.scatter(values, idx + jitter, s=21, facecolors="none", edgecolors="#60656b",
                       linewidths=.8, alpha=.85, zorder=3)
            ax.scatter(np.median(values), idx, marker="|", s=155, color="#e88525",
                       linewidths=1.4, zorder=4)
            coverage[method] = len(values)
        ax.set(title=title, xlabel=unit)
        if rat == "achilles":
            limits = (20, 80) if metric == "test_total_r2" else (0, 25)
            values = subset.loc[subset["metric"] == metric, "value"]
            ax.set_xlim(min(limits[0], values.min() - 2), max(limits[1], values.max() + 2))
        ax.grid(axis="x", color="#dfe2e5", alpha=.75, linewidth=.7)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(range(len(LABELS)), list(LABELS.values()), fontsize=9)
    axes[0].set_ylim(len(LABELS) - .48, -.52)
    for label, method in zip(axes[0].get_yticklabels(), LABELS):
        if method in SOFT_LABELS:
            label.set_color("#b62624")
    fig.suptitle(f"Decoding – {rat.capitalize()}", fontsize=15, y=.95)
    fig.legend(handles=[
        Line2D([], [], marker="o", color="#60656b", markerfacecolor="none",
               linestyle="none", label="Individual run"),
        Line2D([], [], marker="|", color="#e88525", linestyle="none", markersize=13, label="Median"),
    ], loc="lower center", bbox_to_anchor=(.62, .045), ncol=2, frameon=False)
    folder = FIG2D / "plot/d" / rat.capitalize()
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"FIGURE_2D_{rat.upper()}_SAMPLING_RIDOTTO"
    files = [folder / f"{stem}.{ext}" for ext in ("png", "pdf")]
    for file in files:
        save_plot(fig, file, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    provenance = FIG2D / "provenienza/d" / rat.capitalize()
    provenance.mkdir(parents=True, exist_ok=True)
    inputs = (STATS / "heldout_decoding.csv", OUT / "campaign_state.json", BASELINE)
    record = {
        "rat": rat,
        "split": "held-out test",
        "aggregation": "Mean over 3 folds per seed, median over seed means. PCA deterministic.",
        "encoder_fits_launched": 0,
        "seed_points": coverage,
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in inputs},
        "output_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in files},
    }
    (provenance / f"{stem}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main(consistency_only: bool = False, figure1e_only: bool = False) -> None:
    state = json.loads((OUT / "campaign_state.json").read_text(encoding="utf-8"))
    if state["status"] != "complete" or state["completed"] != 444 or state["reused"] != 36:
        raise ValueError("Expected the completed 444-fit campaign with 36 additional reused fits")
    matrix_name = "figure1e_cross_subject_matrix_values.csv"
    points_name = "ed4_plot_values_paper_aggregation.csv"
    matrix = pd.read_csv(STATS / matrix_name)
    consistency = pd.read_csv(STATS / points_name)
    previous = OUT.parent / "seed_extension_10seed/paper_statistics_10seed/run_001"
    render_statistics(matrix, consistency, display_labels=CONSISTENCY_LABELS,
                      figure1e_only=figure1e_only)
    for panel, name in (("fig1e", matrix_name), ("ext4", points_name)):
        if figure1e_only and panel == "ext4":
            break
        folder = ROOT / "results/figura_1" / panel / "output/plot/sampling_ridotto"
        stems = (FIG1E_STEMS if panel == "fig1e" else
                 [f"ED4_{rat.upper()}_CONSISTENCY" for rat in RATS])
        files = [folder / f"{stem}.{ext}" for stem in stems for ext in ("png", "pdf")]
        (folder / "PROVENANCE.json").write_text(json.dumps({
            "split": "train",
            "encoder_fits_launched": 0,
            "input_sha256": {str(path.relative_to(ROOT)): sha256(path)
                             for path in (STATS / name, previous / name, OUT / "campaign_state.json")},
            "output_sha256": {file.name: sha256(file) for file in files},
        }, indent=2) + "\n", encoding="utf-8")
    print("Figure 1E exported" if figure1e_only else "Figure 1E and Ext4 exported", flush=True)
    if not (consistency_only or figure1e_only):
        points = decoding_points()
        for rat in RATS:
            render_decoding(points, rat)
            print(f"Figure 2D exported: {rat}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--consistency-only", action="store_true")
    scope.add_argument("--figure1e-only", action="store_true")
    args = parser.parse_args()
    main(consistency_only=args.consistency_only, figure1e_only=args.figure1e_only)
