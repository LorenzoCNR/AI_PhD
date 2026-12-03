"""Render the four descriptive Soft panels of monkey Figure 3B."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_figure3b_comparison as paper_plot
from figure3_style import add_direction_colorbar
from plot_figure3b_paper_plus_soft_time import (
    OUTPUT, PROJECT, SOFT_100, plot_trajectories, read_soft, sha256,
)


SOFT_DIRECTION = PROJECT / "results/user_soft_monkey_figure3b_direction_4d_v1"
SEED = 42


def reference(path: Path, manifest: Path, config: dict) -> dict:
    return {
        "embedding": path.relative_to(PROJECT).as_posix(),
        "embedding_sha256": sha256(path),
        "manifest": manifest.relative_to(PROJECT).as_posix(),
        "manifest_sha256": sha256(manifest),
        "config": config,
    }


def save(fig, path: Path) -> None:
    temp = path.with_stem(f".{path.stem}.rendering")
    try:
        fig.savefig(temp, dpi=300, bbox_inches="tight", facecolor="white")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    trial_record = json.loads(paper_plot.TRIAL_PROVENANCE.read_text(encoding="utf-8"))
    active_ids = np.asarray(trial_record["session_trial_indices_by_split"]["active"]["all"])
    trial_length = int(trial_record["trial_length_bins"])
    expected_keys = np.sort((active_ids[:, None] * trial_length
                             + np.arange(trial_length)).ravel())
    cebra = paper_plot.ROOT / "stage02_embedding/figure3b_e_active_target_4d/seed_42"
    _, reference_direction, _, _ = paper_plot.read(
        cebra / "all_trials.npz", "embedding_raw", cebra / "EMBEDDING_PROVENANCE.json",
        False, active_ids, trial_length, expected_keys,
    )

    panel_height, legend_height = 8.3, .76
    figure_height = panel_height + legend_height
    fig, axes = plt.subplots(2, 2, figsize=(10.3, figure_height), layout="constrained")
    fig.get_layout_engine().set(rect=(0, legend_height / figure_height, 1, panel_height / figure_height))
    sources = {}
    for row, (architecture, network) in enumerate((("cnn", "CNN"), ("transformer", "Transformer"))):
        direction_folder = SOFT_DIRECTION / architecture / f"seed_{SEED}"
        direction_path = direction_folder / "embedding.npz"
        direction_manifest = direction_folder / "manifest.json"
        record = json.loads(direction_manifest.read_text(encoding="utf-8"))
        if record["actual_updates"] != 10_000 or sha256(direction_path) != record["embedding_sha256"]:
            raise ValueError(f"Direction fit does not match its saved manifest: {direction_path}")
        direction_z, direction_y, _, _ = paper_plot.read(
            direction_path, "embedding", direction_manifest, True, active_ids,
            trial_length, expected_keys, require_valid_context=False,
        )
        time_z, time_y, time_source = read_soft(
            SOFT_100 / architecture / f"seed_{SEED}", expected_keys,
        )
        if time_source["config"]["time_offset"] != 100:
            raise ValueError(f"Unexpected temporal offset: {time_source['manifest']}")
        if direction_z.shape != (len(expected_keys), 4):
            raise ValueError(f"Expected 4D Direction embedding: {direction_path}")
        if not all(np.array_equal(y, reference_direction) for y in (direction_y, time_y)):
            raise ValueError(f"Direction labels differ from the 3B reference: {network}")
        for axis, name, embedding, labels, dims, source in (
            (axes[row, 0], "Direction", direction_z, direction_y, (2, 0),
             reference(direction_path, direction_manifest, record["config"])),
            (axes[row, 1], "Time (+100 ms)", time_z, time_y, (0, 1),
             reference(time_source["embedding"], time_source["manifest"], time_source["config"])),
        ):
            plot_trajectories(axis, embedding, labels, trial_length, dims=dims)
            axis.set_title(f"Soft {network}\n{name}", fontsize=14, pad=5)
            sources[f"{network} {name}"] = {**source, "axes_zero_based": dims}

    add_direction_colorbar(fig)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = [OUTPUT / f"Figure_3b_Soft.{extension}" for extension in ("png", "pdf")]
    for file in files:
        save(fig, file)
    plt.close(fig)
    provenance = OUTPUT.parent / "provenienza/Figure_3b_Soft_PROVENANCE.json"
    provenance.parent.mkdir(parents=True, exist_ok=True)
    provenance.write_text(json.dumps({
        "figure": "3B",
        "seed": SEED,
        "fit_scope": "Full active recording for all four Soft fits",
        "training_performed": False,
        "support": {"trials": len(active_ids), "bins_per_trial": trial_length},
        "plot": "Mean trajectory per target direction in two coordinates of each 4D embedding",
        "direction": "Saved categorical fits use legacy concatenated input at trial edges",
        "direction_colorbar_degrees": list(range(0, 360, 45)),
        "time": "Trial-safe Gaussian target at +100 ms with a 10 ms input context",
        "sources": sources,
        "output_sha256": {file.name: sha256(file) for file in files},
    }, indent=2) + "\n", encoding="utf-8")
    print("\n".join(str(file) for file in files))


if __name__ == "__main__":
    main()
