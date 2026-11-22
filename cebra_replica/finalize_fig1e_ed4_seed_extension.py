"""Wait for the missing fits and metrics, then prepare paper-aggregated tables."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "results/stime_condivise_1e_ext4_2d/seed_extension_10seed"
STATE = QUEUE / "POSTPROCESS_STATE.json"
OUTPUT = QUEUE / "paper_statistics_10seed/run_001"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state(status, detail, **extra):
    record = dict(status=status, detail=detail, pid=os.getpid(),
                  updated_utc=datetime.now(timezone.utc).isoformat(),
                  output=str(OUTPUT.relative_to(ROOT)), no_plots=True,
                  new_fits="piVAE seeds 48-51 only", excluded_soft_conditions=["time_only"], **extra)
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(STATE)
    print(json.dumps(record), flush=True)


def copy_verified(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target):
            raise RuntimeError(f"Refusing to replace a different artifact: {target}")
    else:
        shutil.copy2(source, target)
    if sha256(source) != sha256(target):
        raise RuntimeError(f"Delivery hash mismatch: {target}")


def copy_metric_family(source, target, prefix):
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [row for row in reader if row["metric"].startswith(prefix)]
    if not rows:
        raise RuntimeError(f"No {prefix} metrics in {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    QUEUE.mkdir(parents=True, exist_ok=True)
    lock = QUEUE / "POSTPROCESS.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat()), stream)
    try:
        state("waiting", "Wait for all 48 missing piVAE fits and the full ten-seed score tables before calculating final statistics.")
        while True:
            record = json.loads((QUEUE / "QUEUE_STATE.json").read_text(encoding="utf-8-sig"))
            if record["status"] == "complete":
                break
            if record["status"] == "failed":
                raise RuntimeError(f"Upstream queue failed: {record['detail']}")
            if not args.wait:
                raise RuntimeError("Fit/metric queue has not finished. Use --wait to schedule postprocessing.")
            time.sleep(30)

        fit_root = ROOT / "results/rat_paper_fig1e_ed4_10seed_v2/pivae_extension_1000ep_seed48_51"
        campaign = json.loads((fit_root / "CAMPAIGN_STATE.json").read_text(encoding="utf-8-sig"))
        if campaign["status"] != "complete" or campaign["completed_fits"] != 48:
            raise RuntimeError("The piVAE extension is not complete at 48/48 fits")
        cells = set()
        for path in (fit_root / "runs").rglob("run.json"):
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["status"] != "complete":
                continue
            config = record["config"]
            if config["epochs"] != 1000 or record["epochs_completed"] != 1000:
                raise RuntimeError(f"Unexpected piVAE epoch count: {path}")
            key = config["rat"], config["fold"], config["seed"]
            if key in cells or config["seed"] not in (48, 49, 50, 51) or not record.get("device"):
                raise RuntimeError(f"Duplicate, unexpected seed, or non-GPU fit: {path}")
            cells.add(key)
        if len(cells) != 48:
            raise RuntimeError(f"Expected 48 unique complete piVAE cells, found {len(cells)}")

        metrics = QUEUE / "run_001"
        inventory = {}
        with (metrics / "embedding_inventory.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if "time_only" in row["method"]:
                    raise RuntimeError("Legacy Soft time_only unexpectedly entered current results")
                inventory.setdefault((row["method"], row["rat"], row["fold"]), set()).add(row["seed"])
        for (method, rat, fold), seeds in inventory.items():
            expected = {"deterministic"} if method == "PCA" else {str(seed) for seed in range(42, 52)}
            if seeds != expected:
                raise RuntimeError(f"Unexpected seed coverage: {method}/{rat}/{fold}: {sorted(seeds)}")
        if len(inventory) != 12 * 4 * 3:
            raise RuntimeError(f"Unexpected method/rat/fold coverage: {len(inventory)}")
        state("running", "All missing fits complete; compute paper-style median/quantile tables retaining seed and subject pairs.", piVAE_fits_complete=len(cells))
        command = [sys.executable, "-u", str(ROOT / "cebra_replica/rat_ed4_variance_audit.py"),
                   "--metric-root", str(metrics), "--output-root", str(OUTPUT)]
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            raise RuntimeError(f"Paper statistic calculation exited with code {result.returncode}")

        targets = {
            ROOT / "results/figura_1/fig1e/output/metriche/paper_statistics_10seed/run_001":
                ("figure1e_cross_subject_matrix_values.csv", "manifest.json"),
            ROOT / "results/figura_1/ext4/output/metriche/paper_statistics_10seed/run_001":
                ("effect_of_peer_averaging.csv", "local_vs_paper.csv", "dispersion_by_aggregation.csv", "manifest.json", "LEGGIMI.md"),
        }
        delivery = {}
        for target, names in targets.items():
            for name in names:
                copy_verified(OUTPUT / name, target / name)
                delivery[str((target / name).relative_to(ROOT))] = sha256(target / name)
        target = ROOT / "results/figura_1/ext4/output/metriche/paper_statistics_10seed/run_001"
        for name in ("ed4_plot_values_paper_aggregation.csv", "ed4_summary_paper_aggregation.csv"):
            copy_metric_family(OUTPUT / name, target / name, "train_")
            delivery[str((target / name).relative_to(ROOT))] = sha256(target / name)
        target = ROOT / "results/figura_2/fig2d/output/metriche/from_fig1e_ext4_10seed/run_001"
        for source, name in ((metrics / "heldout_decoding.csv", "heldout_decoding.csv"),
                             (OUTPUT / "manifest.json", "manifest.json")):
            copy_verified(source, target / name)
            delivery[str((target / name).relative_to(ROOT))] = sha256(target / name)
        for source_name, name in (("ed4_plot_values_paper_aggregation.csv", "decoding_points.csv"),
                                  ("ed4_summary_paper_aggregation.csv", "decoding_summary.csv")):
            copy_metric_family(OUTPUT / source_name, target / name, "test_")
            delivery[str((target / name).relative_to(ROOT))] = sha256(target / name)
        (QUEUE / "PAPER_STATISTICS_DELIVERY.json").write_text(json.dumps(dict(
            status="complete", scientific_encoder_fits_added=48,
            fits_reused="All existing CEBRA/Soft/UMAP/t-SNE/PCA and piVAE seeds 42-47",
            aggregation="Average over 3 folds only; retain directed peers; median over the resulting points",
            plots_generated=False, outputs_sha256=delivery), indent=2), encoding="utf-8")
        state("complete", "48 missing piVAE fits and ten-seed tables complete; paper-style statistics saved in shared and per-figure folders. No plots generated.",
              piVAE_fits_complete=48, delivery_files=len(delivery))
    except BaseException as exc:
        state("failed", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
