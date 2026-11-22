"""Render CEBRA-stock diagnostics in the Figure 2c layout and audit the outputs."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnostics_plots
from prepare_data import DEFAULT_OUTPUT, sha256

ROOT = DEFAULT_OUTPUT / "Achilles_CEBRA_sample"
RAT = "achilles"
MODEL = "cebra_cnn"
SCOPES = ("split", "full")
CONDITIONS = diagnostics_plots.CONDITIONS


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write an empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_combined_loss(directory: Path, scope: str) -> None:
    """Keep one Figure 2c-style loss plot per scope with all six conditions."""
    marker = json.loads((directory / "diagnostics_run.json").read_text(encoding="utf-8"))
    if marker.get("root") != str(ROOT.resolve()) or marker.get("scope") != scope or marker.get("model") != MODEL:
        raise ValueError(f"diagnostics ownership mismatch: {directory}")
    data = pd.read_csv(directory / "loss_data.csv")
    required = {"condition", "update", "train_loss"}
    if not required <= set(data.columns):
        raise ValueError(f"invalid loss_data.csv: {directory}")
    if len(data) != len(CONDITIONS) * 10_000 or set(data["condition"]) != set(CONDITIONS):
        raise ValueError(f"expected six complete loss curves for {scope}")
    for condition in CONDITIONS:
        rows = data.loc[data["condition"] == condition].sort_values("update")
        if len(rows) != 10_000 or not np.isfinite(rows[["update", "train_loss"]].to_numpy()).all():
            raise ValueError(f"expected 10,000 finite loss values for {scope}/{condition}")
    if not all((directory / f"loss.{suffix}").is_file() for suffix in ("png", "pdf")):
        raise FileNotFoundError(f"combined loss figure missing in {directory}")
    manifest_path = directory / "diagnostics_complete.json"
    artifacts = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(not (directory / name).is_file() or sha256(directory / name) != digest
           for name, digest in artifacts.items()):
        raise ValueError(f"diagnostic artifact hash mismatch in {directory}")


def main() -> None:
    state = json.loads((ROOT / "CAMPAIGN_STATE.json").read_text(encoding="utf-8"))
    if state.get("status") != "complete" or state.get("done") != 12:
        raise RuntimeError("all 12 stock CEBRA fits must finish before diagnostics")

    diagnostics = {}
    for scope in SCOPES:
        directory = ROOT / "plot" / scope / RAT / MODEL
        diagnostics_plots.run(ROOT, scope, RAT, MODEL, directory, 0, 1)
        check_combined_loss(directory, scope)
        diagnostics[scope] = directory

    fit_rows = []
    manifest_hashes = {}
    for scope in SCOPES:
        for condition in CONDITIONS:
            folder = ROOT / "fits" / scope / RAT / MODEL / condition
            manifest_path = folder / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("scope"), manifest.get("rat"), manifest.get("model"), manifest.get("condition")) != (
                scope, RAT, MODEL, condition
            ):
                raise ValueError(f"fit identity mismatch: {manifest_path}")
            for name, expected in manifest["artifacts"].items():
                if sha256(folder / name) != expected:
                    raise ValueError(f"fit artifact hash mismatch: {folder / name}")
            history = pd.read_csv(folder / "training_history.csv")
            if len(history) != 10_000 or not np.isfinite(history["train_loss"].to_numpy()).all():
                raise ValueError(f"invalid training history: {folder}")
            fit_rows.append({
                "scope": scope, "rat": RAT, "condition": condition,
                "updates": manifest["updates"], "embedding_dimension": manifest["embedding_dimension"],
                "batch_size": manifest["batch_size"], "learning_rate": manifest["learning_rate"],
                "temperature": manifest["temperature"], "device": manifest["device"],
                "duration_seconds": manifest["duration_seconds"],
                "first_loss": float(history["train_loss"].iloc[0]),
                "final_loss": float(history["train_loss"].iloc[-1]),
                "manifest_sha256": sha256(manifest_path),
            })
            manifest_hashes[f"fits/{scope}/{RAT}/{MODEL}/{condition}/manifest.json"] = sha256(manifest_path)
    write_csv(ROOT / "TABLE_CEBRA_FITS.csv", fit_rows)

    stock_audit = json.loads((ROOT / "STOCK_SAMPLER_AUDIT.json").read_text(encoding="utf-8"))
    pool_rows = []
    for record in stock_audit["records"].values():
        pool_rows.append({key: record[key] for key in (
            "scope", "condition", "dataloader", "distribution", "conditional",
            "continuous_index_dtype", "continuous_index_shape", "stock_difference_pool_size",
            "zero_placeholder_count_at_start", "nonzero_pair_count",
            "cross_trial_label_differences_in_pool", "within_trial_label_differences_in_pool",
        )})
    write_csv(ROOT / "TABLE_STOCK_SAMPLER_POOL.csv", pool_rows)

    decoder = pd.read_csv(diagnostics["split"] / "knn_metrics.csv")
    decoder.insert(0, "rat", RAT)
    decoder.insert(1, "scope", "split")
    decoder.to_csv(ROOT / "TABLE_DIRECTION_DECODING.csv", index=False)

    plot_lines = [
        "# Achilles CEBRA stock-sampler outputs", "",
        "All figures are CEBRA-only and use the same Figure 2c renderer, layout, and colors as the existing `plot/{scope}/{rat}/cebra_cnn` results.",
        "The 3D embeddings use the 2×3 condition grid, with `cool` for left trials and `viridis` for right trials; each condition has its own loss figure.", "",
        "- `plot/split/achilles/cebra_cnn/embedding_train.png`: six conditions, train support.",
        "- `plot/split/achilles/cebra_cnn/embedding_test.png`: six conditions, held-out test support.",
        "- `plot/full/achilles/cebra_cnn/embedding_full.png`: six conditions, descriptive full support.",
        "- `plot/{split,full}/achilles/cebra_cnn/loss.png`: one loss figure per scope, with all six condition curves and the Figure 2c legend/colors.",
        "- The same figures are exported as PDF. `ari.csv`, `silhouette.csv`, `cka.csv`, and `knn_metrics.csv` contain the diagnostics and held-out decoding.",
        "- `TABLE_CEBRA_FITS.csv` and `TABLE_STOCK_SAMPLER_POOL.csv` summarize fits and the stock displacement pool.",
        "- No Soft fits or Soft outputs are included in this campaign.",
    ]
    (ROOT / "PLOT_INDEX.md").write_text("\n".join(plot_lines) + "\n", encoding="utf-8")

    decoder_lines = [
        "# Direction decoding on held-out Achilles test data", "",
        "kNN is fitted on train, k is selected on validation by balanced accuracy, and test is evaluated once.",
        "One rat and one split are available; values are descriptive.", "",
        "| Condition | k | Validation balanced accuracy | Test accuracy | Test balanced accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in decoder.to_dict(orient="records"):
        decoder_lines.append(
            f"| {row['condition']} | {row['selected_k']} | {row['valid_balanced_accuracy']:.3f} | "
            f"{row['test_accuracy']:.3f} | {row['test_balanced_accuracy']:.3f} |"
        )
    report_lines = [
        "# Audit CEBRA stock — Achilles", "",
        "Campagna ricreata da zero con 12 fit CEBRA e nessun fit Soft: sei condizioni (Position, Direction, Position + Direction e relativi shuffle) in scope split e full.",
        "Tutti i fit usano CEBRA 0.5.0 stock, `ContinuousDataLoader` e `TimedeltaDistribution`; non passano `trial_ids` e non applicano il sampler trial-safe.",
        "Parametri: embedding 3D, 10.000 update, batch 512, offset10-model, 32 unità nascoste, Adam 3e-4, InfoNCE/cosine, temperatura 1, `time_delta=10`.",
        "Il buffer stock include i primi dieci displacement nulli e differenze `label[i] - label[i-10]`, anche ai confini dei trial; i dettagli sono in `STOCK_SAMPLER_AUDIT.json`.",
        "Plot di embedding: stessi colori, scala e griglia 2×3 dei diagnostici CEBRA nella cartella 2c esistente. Per ciascuno scope la loss è un unico grafico con le sei condizioni sovrapposte, legenda e colori standard.",
        "I test comprendono kNN direzione su test held-out, ARI, silhouette e CKA nei file di `plot/{scope}/achilles/cebra_cnn`. Il fit full è descrittivo e non ha test held-out.",
        "", "## Decoder sul test held-out", "", *decoder_lines[2:], "",
        "Tutti i manifest e gli artefatti sono verificati con SHA-256; il dettaglio di ogni diagnostico è registrato in `diagnostics_complete.json`.",
    ]
    (ROOT / "AUDIT_CEBRA_STOCK.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    (ROOT / "LEGGIMI.md").write_text(
        "# Achilles — CEBRA sampler originale\n\n"
        "La cartella contiene solo i nuovi fit CEBRA stock, i plot standard della Figura 2c, le loss separate e i test. "
        "Non sono stati allenati modelli Soft né generati plot comparativi con Soft. Gli input congelati e le permutazioni sono quelli già registrati nella cartella 2c.\n\n"
        "Vedi `PLOT_INDEX.md`, `AUDIT_CEBRA_STOCK.md`, `TABLE_CEBRA_FITS.csv` e `FINAL_VERIFICATION.json`.\n",
        encoding="utf-8",
    )

    diagnostic_hashes = {}
    expected_plot_names = []
    for scope, directory in diagnostics.items():
        complete_path = directory / "diagnostics_complete.json"
        artifacts = json.loads(complete_path.read_text(encoding="utf-8"))
        for name, expected in artifacts.items():
            path = directory / name
            if not path.is_file() or sha256(path) != expected:
                raise ValueError(f"diagnostic output hash mismatch: {path}")
        expected_plot_names.extend(name for name in artifacts if name.lower().endswith((".png", ".pdf")))
        diagnostic_hashes[f"plot/{scope}/{RAT}/{MODEL}/diagnostics_complete.json"] = sha256(complete_path)
    verification = {
        "status": "complete", "campaign": "CEBRA-only stock sampler", "rat": RAT,
        "fit_count": len(fit_rows), "expected_fit_count": 12,
        "all_fit_devices_cuda": all(row["device"].startswith("cuda") for row in fit_rows),
        "all_updates_10000": all(row["updates"] == 10_000 for row in fit_rows),
        "all_dimensions_3": all(row["embedding_dimension"] == 3 for row in fit_rows),
        "stock_sampler_audit_pass": stock_audit.get("status") == "pass" and stock_audit.get("trial_safe") is False,
        "soft_fit_refit": False, "soft_comparison_generated": False,
        "loss_figures": 2, "loss_curves_per_figure": 6,
        "diagnostic_artifact_hashes_pass": True,
        "manifest_hashes": manifest_hashes, "diagnostic_hashes": diagnostic_hashes,
        "diagnostic_plot_artifact_count": len(expected_plot_names),
        "errors": [],
    }
    (ROOT / "FINAL_VERIFICATION.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": verification["status"], "fit_count": len(fit_rows),
        "loss_figures": 2, "loss_curves_per_figure": 6,
        "diagnostic_plot_artifacts": len(expected_plot_names),
        "soft_fit_refit": False, "soft_comparison_generated": False,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
