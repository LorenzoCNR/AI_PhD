"""Render the paper-methods-only Figure 3b from frozen local embeddings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_figure3b_comparison as paper_plot
from figure3_style import add_direction_colorbar


PROJECT = Path(__file__).resolve().parents[2]
PAPER = PROJECT / "results/monkey_figure3_paper_v1"
OUTPUT = PROJECT / "results/figura_3/b/plot"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    baseline = PAPER / "stage02_embedding"
    other = PAPER / "stage02_embedding_baselines"
    specs = [
        ("CEBRA\nDirection", baseline / "figure3b_e_active_target_4d/seed_42/all_trials.npz",
         "embedding_raw", baseline / "figure3b_e_active_target_4d/seed_42/EMBEDDING_PROVENANCE.json", (2, 0), False),
        ("conv-piVAE\nq(z|x, direction)", other / "conv_pivae/seed_42/all_trials.npz",
         "with_label_raw", other / "conv_pivae/seed_42/EMBEDDING.json", (2, 3), True),
        ("CEBRA\nTime", baseline / "figure3b_active_time_4d/seed_42/all_trials.npz",
         "embedding_raw", baseline / "figure3b_active_time_4d/seed_42/EMBEDDING_PROVENANCE.json", (0, 1), False),
        ("t-SNE", other / "opentsne/seed_42/all_trials.npz",
         "embedding_raw", other / "opentsne/seed_42/EMBEDDING.json", (0, 1), True),
        ("UMAP", other / "umap/seed_42/all_trials.npz",
         "embedding_raw", other / "umap/seed_42/EMBEDDING.json", (0, 1), True),
    ]
    trial_record = json.loads(paper_plot.TRIAL_PROVENANCE.read_text(encoding="utf-8"))
    active_trial_ids = np.asarray(
        trial_record["session_trial_indices_by_split"]["active"]["all"], dtype=np.int64)
    trial_length = int(trial_record["trial_length_bins"])
    expected_keys = np.sort(np.repeat(active_trial_ids, trial_length) * trial_length
                            + np.tile(np.arange(trial_length, dtype=np.int64), len(active_trial_ids)))
    loaded = [paper_plot.read(path, key, manifest, ordinal, active_trial_ids,
                              trial_length, expected_keys)
              for _, path, key, manifest, _, ordinal in specs]
    if not all(np.array_equal(item[2], loaded[0][2]) for item in loaded):
        raise ValueError("Paper methods do not share aligned trial/time support")
    if not all(np.array_equal(item[1], loaded[0][1]) for item in loaded):
        raise ValueError("Paper methods do not share direction labels")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / "Figure_3b_CEBRA_and_baselines"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    provenance = OUTPUT / "Figure_3b_CEBRA_and_baselines_PROVENANCE.json"
    with plt.rc_context({"figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white"}):
        panel_height, legend_height = 5, .76
        figure_height = panel_height + legend_height
        figure, axes = plt.subplots(1, len(specs), figsize=(22, figure_height))
        for axis, spec, data in zip(axes, specs, loaded):
            title, _, _, _, dims, _ = spec
            embedding, direction = data[0], data[1]
            if title.startswith("conv-piVAE"):
                # This piVAE posterior is effectively constant over time within
                # each trial, so its trial-averaged timecourse collapses to eight
                # points. Show the actual posterior means as a direction-colored
                # cloud instead of implying that it learned temporal trajectories.
                for direction_id in range(8):
                    selected = direction == direction_id
                    points = embedding[selected][:, dims]
                    axis.scatter(points[:, 0], points[:, 1],
                                 color=paper_plot.DIRECTION_COLORS[direction_id],
                                 s=18, alpha=.08, linewidths=0, rasterized=True)
                    center = points.mean(axis=0)
                    axis.scatter(center[0], center[1],
                                 color=paper_plot.DIRECTION_COLORS[direction_id],
                                 s=70, edgecolors="black", linewidths=.7, zorder=5)
                    axis.annotate(str(direction_id + 1), center, xytext=(4, 4),
                                  textcoords="offset points", fontsize=8, zorder=6)
                axis.set_title("conv-piVAE\nq(z|x, direction): 8 collapsed clusters", fontsize=14)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                continue
            trials = embedding.reshape(-1, trial_length, embedding.shape[1])
            labels = direction.reshape(-1, trial_length)[:, 0]
            for direction_id in range(8):
                selected = trials[labels == direction_id]
                if not len(selected):
                    raise ValueError(f"Missing direction {direction_id} in {title}")
                mean = selected.mean(axis=0)
                axis.plot(mean[:, dims[0]], mean[:, dims[1]],
                          color=paper_plot.DIRECTION_COLORS[direction_id], linewidth=2.2)
            axis.set_title(title, fontsize=14)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        figure.subplots_adjust(left=.015, right=.99,
                               top=(legend_height + .90 * panel_height) / figure_height,
                               bottom=(legend_height + .04 * panel_height) / figure_height,
                               wspace=.08)
        add_direction_colorbar(figure)
        figure.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
        figure.savefig(pdf, bbox_inches="tight", facecolor="white")
        plt.close(figure)

    record = {
        "figure": "3b paper methods only",
        "support": f"{len(active_trial_ids)} active trials x {trial_length} bins; aligned by trial_id/time_id",
        "seed": 42,
        "methods": {spec[0]: {"embedding": str(spec[1].relative_to(PROJECT)),
                              "sha256": data[3]} for spec, data in zip(specs, loaded)},
        "conv_pivae_output": "with_label_raw (q(z|x, direction) posterior mean)",
        "conv_pivae_display": "all posterior means, colored by direction; the fitted posterior is effectively time-invariant within trial, so its mean trajectory collapses to points",
        "direction_colorbar_degrees": list(range(0, 360, 45)),
        "figures": {png.name: sha256(png), pdf.name: sha256(pdf)},
    }
    provenance.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE {stem}")


if __name__ == "__main__":
    main()
