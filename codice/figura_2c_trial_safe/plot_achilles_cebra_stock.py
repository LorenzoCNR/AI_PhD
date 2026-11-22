"""Make CEBRA-only plots and tables for the Achilles stock-sampling campaign."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from prepare_data import DEFAULT_OUTPUT, sha256

ROOT = DEFAULT_OUTPUT / "Achilles_CEBRA_sample"
PLOT_ROOT = ROOT / "plots"
CONDITIONS = (
    "position", "direction", "position_direction",
    "position_shuffled", "direction_shuffled", "position_direction_shuffled",
)
LABELS = {
    "position": "Position",
    "direction": "Direction",
    "position_direction": "Position + Direction",
    "position_shuffled": "Position shuffled",
    "direction_shuffled": "Direction shuffled",
    "position_direction_shuffled": "Position + Direction shuffled",
}
POSITION_NORM = Normalize(vmin=0.0, vmax=1.6)
DIRECTION_CMAP = ListedColormap(["#376B9A", "#C45A4A"])
DIRECTION_NORM = BoundaryNorm([-0.5, 0.5, 1.5], DIRECTION_CMAP.N)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_fit(scope: str, condition: str, support: str) -> tuple[dict, dict]:
    folder = ROOT / "fits" / scope / "achilles" / "cebra_cnn" / condition
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("scope"), manifest.get("rat"), manifest.get("condition"), manifest.get("model")) != (
        scope, "achilles", condition, "cebra_cnn"
    ):
        raise ValueError(f"fit manifest identity mismatch: {manifest_path}")
    for name, digest in manifest["artifacts"].items():
        path = folder / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"fit artifact hash mismatch: {path}")
    history = np.genfromtxt(folder / "training_history.csv", delimiter=",", names=True)
    if len(history) != 10_000 or not np.isfinite(history["train_loss"]).all():
        raise ValueError(f"invalid training history: {folder}")
    embedding_path = folder / f"{support}_embedding.npz"
    with np.load(embedding_path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    z = data["embedding_unit"]
    n = len(data["source_id"])
    if z.shape != (n, 3) or not np.isfinite(z).all():
        raise ValueError(f"invalid 3D embedding: {embedding_path}")
    for field in ("trial_id", "time_id", "true_position", "true_direction"):
        if data[field].shape != (n,):
            raise ValueError(f"unaligned {field}: {embedding_path}")
    return manifest, {"history": history, **data}


def save_plot(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def embedding_figure(scope: str, support: str, embeddings: dict[str, dict], color_by: str) -> None:
    # Keep Figure 2c's established condition-by-row layout and color conventions.
    fig = plt.figure(figsize=(6, 4.2 * len(CONDITIONS)))
    mapper = None
    direction_values = np.sort(np.unique(np.concatenate([
        embeddings[condition]["true_direction"] for condition in CONDITIONS
    ])))
    if len(direction_values) != 2:
        raise ValueError(f"expected two direction classes, got {direction_values}")
    direction_codes = {value: index for index, value in enumerate(direction_values)}
    for index, condition in enumerate(CONDITIONS):
        ax = fig.add_subplot(len(CONDITIONS), 1, index + 1, projection="3d")
        data = embeddings[condition]
        z = data["embedding_unit"]
        if color_by == "position":
            mapper = ax.scatter(*z.T, c=data["true_position"], cmap="viridis",
                                norm=POSITION_NORM, s=3, rasterized=True)
        else:
            codes = np.asarray([direction_codes[value] for value in data["true_direction"]])
            mapper = ax.scatter(*z.T, c=codes, cmap=DIRECTION_CMAP,
                                norm=DIRECTION_NORM, s=3, rasterized=True)
        ax.set_title(f"CEBRA (stock sampler)\n{LABELS[condition]}")
        ax.set_xlabel("Embedding 1")
        ax.set_ylabel("Embedding 2")
        ax.set_zlabel("Embedding 3")
        ax.tick_params(labelsize=8, pad=1)
    fig.subplots_adjust(left=0.02, right=0.87, top=0.96, bottom=0.04, hspace=0.40)
    if color_by == "position":
        bar = fig.colorbar(mapper, cax=fig.add_axes([0.90, 0.22, 0.018, 0.55]))
        bar.set_label("True position (m)")
    else:
        bar = fig.colorbar(mapper, cax=fig.add_axes([0.90, 0.22, 0.018, 0.55]), ticks=[0, 1])
        bar.ax.set_yticklabels([str(value) for value in direction_values])
        bar.set_label("True direction")
    support_label = "held-out test" if support == "test" else support
    fig.suptitle(f"Achilles — {scope}, {support_label}: CEBRA stock sampler", y=0.985)
    save_plot(fig, PLOT_ROOT / f"embedding_{scope}_{support}_by_{color_by}")


def loss_figure(scope: str, histories: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(len(CONDITIONS), 1, figsize=(6, 2.4 * len(CONDITIONS)),
                             sharex=True, squeeze=False)
    for ax, condition in zip(axes.flat, CONDITIONS):
        history = histories[condition]
        ax.plot(history["update"], history["train_loss"], color="#315C85", lw=1.1)
        ax.set_title(f"CEBRA (stock sampler)\n{LABELS[condition]}")
        ax.set_xlabel("Update")
        ax.set_ylabel("Training loss")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Achilles / {scope}: training loss trajectories", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save_plot(fig, PLOT_ROOT / f"training_loss_{scope}")


def decode_direction(embeddings: dict[str, dict]) -> tuple[list[dict], list[dict], list[dict]]:
    train, valid, test = (embeddings[name] for name in ("train", "valid", "test"))
    classes, y_train = np.unique(train["true_direction"], return_inverse=True)
    if len(classes) != 2:
        raise ValueError("expected exactly two direction labels")
    grid = np.arange(1, 100, 2)
    candidates = grid[grid <= len(y_train)]
    if not len(candidates):
        raise ValueError("no valid k values")
    model = NearestNeighbors(n_neighbors=int(candidates[-1])).fit(train["embedding_unit"])
    valid_neighbors = model.kneighbors(valid["embedding_unit"], return_distance=False)
    valid_votes = np.cumsum(y_train[valid_neighbors], axis=1)
    rows = []
    for k in candidates:
        pred = classes[(valid_votes[:, k - 1] * 2 > k).astype(int)]
        rows.append({
            "k": int(k),
            "valid_accuracy": float(accuracy_score(valid["true_direction"], pred)),
            "valid_balanced_accuracy": float(balanced_accuracy_score(valid["true_direction"], pred)),
        })
    best = max(rows, key=lambda row: (row["valid_balanced_accuracy"], -row["k"]))
    test_neighbors = model.kneighbors(test["embedding_unit"], n_neighbors=best["k"], return_distance=False)
    pred = classes[(y_train[test_neighbors].sum(axis=1) * 2 > best["k"]).astype(int)]
    summary = [{
        "rat": "achilles",
        "condition": "",
        "selected_k": best["k"],
        "valid_balanced_accuracy": best["valid_balanced_accuracy"],
        "test_accuracy": float(accuracy_score(test["true_direction"], pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(test["true_direction"], pred)),
    }]
    predictions = [{
        "source_id": int(source), "trial_id": int(trial),
        "true_direction": int(actual), "predicted_direction": int(guess),
    } for source, trial, actual, guess in zip(
        test["source_id"], test["trial_id"], test["true_direction"], pred
    )]
    return summary, rows, predictions


def main() -> None:
    state = json.loads((ROOT / "CAMPAIGN_STATE.json").read_text(encoding="utf-8"))
    if state.get("status") != "complete" or state.get("done") != 12:
        raise RuntimeError("all 12 CEBRA fits must be complete before plotting")

    fit_rows, pool_rows = [], []
    all_stock = json.loads((ROOT / "STOCK_SAMPLER_AUDIT.json").read_text(encoding="utf-8"))
    for record in all_stock["records"].values():
        pool_rows.append({key: record[key] for key in (
            "scope", "condition", "dataloader", "distribution", "conditional",
            "continuous_index_dtype", "continuous_index_shape", "stock_difference_pool_size",
            "zero_placeholder_count_at_start", "nonzero_pair_count",
            "cross_trial_label_differences_in_pool", "within_trial_label_differences_in_pool",
        )})
    write_csv(ROOT / "TABLE_STOCK_SAMPLER_POOL.csv", pool_rows)

    decoding_rows, validation_rows, prediction_rows = [], [], []
    for scope in ("split", "full"):
        supports = ("train", "valid", "test") if scope == "split" else ("full",)
        loaded = {}
        histories = {}
        for condition in CONDITIONS:
            manifest, train_data = load_fit(scope, condition, "train" if scope == "split" else "full")
            histories[condition] = train_data["history"]
            fit_rows.append({
                "scope": scope,
                "rat": "achilles",
                "condition": condition,
                "updates": manifest["updates"],
                "embedding_dimension": manifest["embedding_dimension"],
                "batch_size": manifest["batch_size"],
                "learning_rate": manifest["learning_rate"],
                "temperature": manifest["temperature"],
                "device": manifest["device"],
                "duration_seconds": manifest["duration_seconds"],
                "first_loss": float(histories[condition]["train_loss"][0]),
                "final_loss": float(histories[condition]["train_loss"][-1]),
                "manifest_sha256": sha256(ROOT / "fits" / scope / "achilles" / "cebra_cnn" / condition / "manifest.json"),
            })
            for support in supports:
                _, embedding = load_fit(scope, condition, support)
                loaded[(condition, support)] = embedding

        loss_figure(scope, histories)
        for support in (("train", "test") if scope == "split" else ("full",)):
            embedding_rows = {condition: loaded[(condition, support)] for condition in CONDITIONS}
            embedding_figure(scope, support, embedding_rows, "position")
            embedding_figure(scope, support, embedding_rows, "direction")

        if scope == "split":
            for condition in CONDITIONS:
                supports_data = {name: loaded[(condition, name)] for name in ("train", "valid", "test")}
                summary, grid, predictions = decode_direction(supports_data)
                summary[0]["condition"] = condition
                decoding_rows.extend(summary)
                validation_rows.extend({"condition": condition, **row} for row in grid)
                prediction_rows.extend({"condition": condition, **row} for row in predictions)

    write_csv(ROOT / "TABLE_CEBRA_FITS.csv", fit_rows)
    write_csv(ROOT / "TABLE_DIRECTION_DECODING.csv", decoding_rows)
    write_csv(ROOT / "TABLE_DIRECTION_DECODING_VALIDATION_GRID.csv", validation_rows)
    write_csv(ROOT / "DIRECTION_TEST_PREDICTIONS.csv", prediction_rows)

    decode_fig, ax = plt.subplots(figsize=(12, 5))
    values = [row["test_balanced_accuracy"] for row in decoding_rows]
    bars = ax.bar([LABELS[row["condition"]] for row in decoding_rows], values, color="#315C85")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Held-out test balanced accuracy")
    ax.set_title("Achilles — CEBRA stock sampler — direction decoding")
    ax.tick_params(axis="x", rotation=18)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center")
    decode_fig.tight_layout()
    save_plot(decode_fig, PLOT_ROOT / "heldout_direction_decoding")

    readme = """# Achilles CEBRA stock-sampling campaign

The campaign contains only new CEBRA fits. Twelve fits were run: six conditions (Position, Direction, Position + Direction, and their three saved shuffles) in split and full scopes. No Soft model was trained or modified.

The model uses the installed upstream CEBRA 0.5.0 `CEBRA` class and its stock `ContinuousDataLoader` / `TimedeltaDistribution`, with no trial IDs or trial-safe adapter. With `time_delta=10`, the stock buffer has length N: its first ten entries are zero; each later entry is `label[i] - label[i-10]`. A displacement index is sampled uniformly from all N entries, added to each reference label, and a nearest neighbor in the full label index is selected as positive. The pool includes cross-trial differences. Stock neural windows also can cross internal trial boundaries.

Settings match the other Figure 2c CEBRA fits: float32 continuous labels, output dimension 3, 10,000 updates, batch 512, offset10-model, 32 hidden units, Adam at 3e-4, InfoNCE/cosine, temperature 1, and `time_delta=10`. Global Python/NumPy/Torch seeds are 42; CEBRA 0.5.0's internal sampler generator is seeded independently, so exact sampler draws are not guaranteed to repeat across reruns.

For split fits, the encoder trains on train, validation selects the odd k in 1..99 for the direction kNN decoder, and test is held out. Full fits use the entire recording and are descriptive. Loss figures share an objective but are still diagnostics; the full-scope metrics are not test estimates.

Embedding panels use true position and true direction to color every condition, including shuffled fits. The colors do not show shuffled training targets.

See `STOCK_SAMPLER_AUDIT.json`, `INPUT_PROVENANCE.json`, the manifests in `fits/`, `TABLE_CEBRA_FITS.csv`, `TABLE_STOCK_SAMPLER_POOL.csv`, and `TABLE_DIRECTION_DECODING.csv`. Figures are in `plots/`. The optional `comparison_with_existing_soft/` directory reads existing Soft outputs from the parent 2c folder; it does not train or modify them.
"""
    (ROOT / "LEGGIMI.md").write_text(readme, encoding="utf-8")
    plot_paths = sorted(path for path in PLOT_ROOT.rglob("*") if path.is_file())
    index_lines = [
        "# Achilles CEBRA stock-sampler outputs",
        "",
        "New fits are CEBRA-only, 3D, and use the unmodified CEBRA 0.5.0 time_delta sampler without trial constraints.",
        "",
        "- `plots/embedding_split_train_by_position.png` and `plots/embedding_split_train_by_direction.png`: train embeddings.",
        "- `plots/embedding_split_test_by_position.png` and `plots/embedding_split_test_by_direction.png`: held-out test embeddings.",
        "- `plots/embedding_full_full_by_position.png` and `plots/embedding_full_full_by_direction.png`: descriptive full-scope embeddings.",
        "- `plots/training_loss_split.png` and `plots/training_loss_full.png`: CEBRA loss by condition.",
        "- `plots/heldout_direction_decoding.png`: direction decoder on the split test set.",
        "- For shuffled fits, colors show the true behavior labels, not the shuffled training targets.",
        "- `TABLE_CEBRA_FITS.csv`, `TABLE_STOCK_SAMPLER_POOL.csv`, `TABLE_DIRECTION_DECODING.csv`: fit, sampler and decoder summaries.",
        "- `comparison_with_existing_soft/` (optional): read-only comparison against existing Soft outputs; no Soft training is performed.",
    ]
    (ROOT / "PLOT_INDEX.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    verification = {
        "status": "complete",
        "cebra_fit_count": len(fit_rows),
        "expected_fit_count": 12,
        "all_fit_devices_cuda": all(row["device"].startswith("cuda") for row in fit_rows),
        "all_updates_10000": all(row["updates"] == 10_000 for row in fit_rows),
        "all_dimensions_3": all(row["embedding_dimension"] == 3 for row in fit_rows),
        "stock_sampler_audit_pass": all_stock.get("status") == "pass" and all_stock.get("trial_safe") is False,
        "fit_manifests": {
            f"fits/{scope}/achilles/cebra_cnn/{condition}/manifest.json": sha256(
                ROOT / "fits" / scope / "achilles" / "cebra_cnn" / condition / "manifest.json"
            )
            for scope in ("split", "full") for condition in CONDITIONS
        },
        "input_and_sampler_records": {
            name: sha256(ROOT / name)
            for name in ("INPUT_PROVENANCE.json", "STOCK_SAMPLER_AUDIT.json", "CAMPAIGN_STATE.json")
        },
        "plots": {str(path.relative_to(ROOT)): sha256(path) for path in plot_paths},
        "reports_and_tables": {
            name: sha256(ROOT / name)
            for name in (
                "LEGGIMI.md", "PLOT_INDEX.md", "TABLE_CEBRA_FITS.csv",
                "TABLE_STOCK_SAMPLER_POOL.csv", "TABLE_DIRECTION_DECODING.csv",
                "TABLE_DIRECTION_DECODING_VALIDATION_GRID.csv", "DIRECTION_TEST_PREDICTIONS.csv",
            )
        },
        "errors": [],
    }
    write_json_path = ROOT / "FINAL_VERIFICATION.json"
    write_json_path.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(f"PLOTS_COMPLETE {ROOT}", flush=True)


if __name__ == "__main__":
    main()
