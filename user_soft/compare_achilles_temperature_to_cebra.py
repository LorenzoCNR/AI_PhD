"""Compare saved Achilles 3D embeddings and training histories without refitting."""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .temperature_grid_achilles_runner import (
    ARCHITECTURES, CONDITIONS, EMBEDDING_TEMPERATURES, METADATA_TEMPERATURES,
    OUTPUT, RAT_PARENT, SEED, TARGETS, UPDATES, eligible_centers, evaluate_soft,
    geometry, sha256, spherical_coverage,
)


RESULTS = OUTPUT / "achilles"
CEBRA = RAT_PARENT / "2c_cebra_continuous_trial_safe/fits/split/achilles/cebra_cnn"
SPLITS = ("train", "valid", "test")
SUPPORTS = ("strict_trial_interior", "all_exported_bins")
ID_KEYS = ("source_id", "trial_id", "time_id")
FIXED_EMBEDDING_TEMPERATURE = 1.0
FIXED_TARGET_TEMPERATURE = 0.5
BATCH_SIZE = 512
METRICS = (
    ("cap95_deg", "cap95_radius_deg_about_mean", 1),
    ("near_antipodal_pct", "near_antipodal_pair_fraction_cos_le_minus_0p9", 100),
    ("resultant_R", "resultant_length", 1),
    ("sphere_occupancy_pct", "equal_area_occupancy_fraction", 100),
    ("sphere_entropy_pct", "equal_area_entropy_fraction", 100),
    ("covariance_effective_rank", "covariance_effective_rank", 1),
    ("mean_centered_hemisphere_pct", "fraction_in_mean_centered_hemisphere", 100),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def check_alignment(left, right, fields, path):
    for left_key, right_key in fields:
        if not np.array_equal(left[left_key].ravel(), right[right_key].ravel()):
            raise ValueError(f"Mismatch for {left_key} in {path}")


def native_history(folder):
    with (folder / "training_history.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["update"]) for row in rows] != list(range(1, UPDATES + 1)):
        raise ValueError(f"Incomplete training history in {folder}")
    values = np.array([float(row["train_loss"]) for row in rows])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite training history in {folder}")
    return values


def compare(row, name, soft, cebra):
    row[f"Soft_{name}"] = round(float(soft), 8)
    row[f"CEBRA_{name}"] = round(float(cebra), 8)
    row[f"Soft_minus_CEBRA_{name}"] = round(float(soft - cebra), 8)


def common_loss(z, labels, manifest, embedding_temp, target_temp):
    result = evaluate_soft(
        torch.as_tensor(z, dtype=torch.float32), labels,
        manifest["config"]["metadata_specs"], scales=manifest["scales"],
        temperature=embedding_temp, metadata_temperature=target_temp,
    )
    entropy = result.diagnostics()["Q_entropy_mean"]
    return float(result.loss), entropy


def spherical_stats(z):
    return {**geometry(z), **spherical_coverage(z)}


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    torch.set_num_threads(2)
    state = read_json(OUTPUT / "GRID_STATE.json")
    records = state["records"]
    temperatures = sorted(EMBEDDING_TEMPERATURES), sorted(METADATA_TEMPERATURES)
    cases = list(itertools.product(TARGETS, ("observed", "shuffle"), ARCHITECTURES, *temperatures))
    if state["status"] != "complete" or len(records) != len(cases):
        raise ValueError("Expected the complete Achilles temperature grid")

    rows, curves = [], []
    for target, condition in itertools.product(TARGETS, ("observed", "shuffle")):
        shuffled = condition == "shuffle"
        cebra_folder = CEBRA / (target + ("_shuffled" if shuffled else ""))
        cebra_manifest = read_json(cebra_folder / "manifest.json")
        if (cebra_manifest["seed"], cebra_manifest["embedding_dimension"]) != (SEED, 3):
            raise ValueError(f"Unexpected CEBRA configuration in {cebra_folder}")
        cebra_history = native_history(cebra_folder)
        permutation_path = RESULTS / "shared" / f"{target}_TRAIN_PERMUTATION.npz"
        permutation = read_archive(permutation_path) if shuffled else None
        permutation_hash = sha256(permutation_path) if shuffled else None
        reference = {}
        all_generator = torch.Generator().manual_seed(SEED + 20000)
        interior_generator = torch.Generator().manual_seed(SEED + 20001)
        for split in SPLITS:
            path = cebra_folder / f"{split}_embedding.npz"
            if sha256(path) != cebra_manifest["artifacts"][path.name]:
                raise ValueError(f"CEBRA embedding hash mismatch in {path}")
            cebra = read_archive(path)
            n = len(cebra["source_id"])
            centers = eligible_centers(SimpleNamespace(
                neural=cebra["source_id"], trial_id=cebra["trial_id"],
                time_id=cebra["time_id"], session_id=np.zeros(n, dtype=int),
            ))
            mask = np.zeros(n, dtype=bool)
            mask[centers] = True
            all_indices = torch.randint(n, (BATCH_SIZE,), generator=all_generator).numpy()
            interior_indices = centers[
                torch.randint(len(centers), (BATCH_SIZE,), generator=interior_generator).numpy()
            ]
            if shuffled and split == "train":
                check_alignment(cebra, permutation, (
                    ("source_id", "recipient_source_id"), ("target_source_id", "donor_source_id"),
                ), path)
                label_order = permutation["permutation"]
            else:
                check_alignment(cebra, cebra, (("source_id", "target_source_id"),), path)
                label_order = np.arange(n)
            z = cebra["embedding_unit"]
            reference[split] = (
                cebra, mask, label_order, {
                    SUPPORTS[0]: (mask, interior_indices, spherical_stats(z[mask])),
                    SUPPORTS[1]: (slice(None), all_indices, spherical_stats(z)),
                },
            )

        for _, _, architecture, embedding_temp, target_temp in (
            case for case in cases if case[:2] == (target, condition)
        ):
            run = next(
                entry for entry in records.values()
                if all(entry["config"][key] == value for key, value in dict(
                    target=target, shuffle=shuffled, architecture=architecture,
                    embedding_temperature=embedding_temp, metadata_temperature=target_temp,
                ).items())
            )
            if run["status"] != "complete":
                raise ValueError(f"Incomplete fit: {run['folder']}")
            folder = Path(run["folder"])
            manifest = read_json(folder / "FIT_MANIFEST.json")
            if shuffled and read_json(folder / "PROVENANCE.json")["permutation"]["saved_sha256"] != permutation_hash:
                raise ValueError(f"Soft shuffle mismatch in {folder}")
            soft_history = native_history(folder)
            soft_diagnostics = {
                item["split"]: item for item in read_json(folder / "FIXED_BATCH_LOSS_DIAGNOSTICS.json")
            }
            soft_shapes = {
                (item["split"], item["support"]): item for item in read_json(folder / "GEOMETRY.json")
            }
            base = {
                "target": CONDITIONS[target], "training_labels": "Shuffle" if shuffled else "Standard",
                "Soft_encoder": architecture.upper() if architecture == "cnn" else "Transformer",
                "CEBRA_encoder": "CNN", "Soft_training_embedding_tau": embedding_temp,
                "Soft_training_target_tau": target_temp, "seed": SEED,
            }
            for update in (1, *range(500, UPDATES + 1, 500)):
                curves.append({
                    **base, "update": update,
                    "Soft_native_train_loss": float(soft_history[update - 1]),
                    "CEBRA_native_train_InfoNCE": float(cebra_history[update - 1]),
                    "Soft_native_train_mean_last_100": float(soft_history[max(0, update-100):update].mean()),
                    "CEBRA_native_train_InfoNCE_mean_last_100": float(cebra_history[max(0, update-100):update].mean()),
                })

            for split in SPLITS:
                path = folder / f"{split}_embedding.npz"
                soft = read_archive(path)
                cebra, mask, label_order, supports = reference[split]
                check_alignment(soft, cebra, (
                    *((key, key) for key in ID_KEYS),
                    ("position", "true_position"), ("direction", "true_direction"),
                ), path)
                if not np.array_equal(mask, soft["valid_mask"]):
                    raise ValueError(f"Trial interior mask mismatch in {path}")
                for support, (keep, indices, cebra_shape) in supports.items():
                    soft_shape = soft_shapes[(split, support)]
                    if len(soft["source_id"][keep]) != soft_shape["n"] or soft_shape["n"] != cebra_shape["n"]:
                        raise ValueError(f"Geometry sample count mismatch in {path}")
                    row = {**base, "split": split, "support": support, "n_bins": soft_shape["n"]}
                    for label, key, factor in METRICS:
                        compare(row, label, soft_shape[key] * factor, cebra_shape[key] * factor)

                    labels = {
                        key: torch.as_tensor(soft[key][label_order[indices]], dtype=dtype)
                        for key, dtype in (("position", torch.float32), ("direction", torch.int64))
                        if key in {spec["key"] for spec in manifest["config"]["metadata_specs"]}
                    }
                    row.update(
                        loss_batch=BATCH_SIZE,
                        loss_label_source="Permuted" if shuffled and split == "train" else "Original",
                        fixed_eval_embedding_tau=FIXED_EMBEDDING_TEMPERATURE,
                        fixed_eval_target_tau=FIXED_TARGET_TEMPERATURE,
                    )
                    for label, tau_e, tau_q in (
                        ("fixed_eval", FIXED_EMBEDDING_TEMPERATURE, FIXED_TARGET_TEMPERATURE),
                        ("grid_eval", embedding_temp, target_temp),
                    ):
                        soft_loss, entropy = common_loss(
                            soft["embedding_unit"][indices], labels, manifest, tau_e, tau_q,
                        )
                        cebra_loss, cebra_entropy = common_loss(
                            cebra["embedding_unit"][indices], labels, manifest, tau_e, tau_q,
                        )
                        if not math.isclose(entropy, cebra_entropy, abs_tol=1e-6):
                            raise ValueError(f"Target entropy mismatch in {path}")
                        if label == "grid_eval" and support == SUPPORTS[1]:
                            if not math.isclose(soft_loss, soft_diagnostics[split]["loss"], abs_tol=2e-5):
                                raise ValueError(f"Could not reproduce the original Soft loss in {path}")
                        row[f"{label}_target_entropy"] = round(entropy, 8)
                        compare(row, f"{label}_cross_entropy", soft_loss, cebra_loss)
                        compare(row, f"{label}_KL", soft_loss - entropy, cebra_loss - entropy)
                    row.update(
                        Soft_native_train_loss_last100=round(float(soft_history[-100:].mean()), 8),
                        CEBRA_native_train_InfoNCE_last100=round(float(cebra_history[-100:].mean()), 8),
                        CEBRA_embedding=str((cebra_folder / path.name).relative_to(RAT_PARENT.parents[2])),
                        Soft_embedding=str(path.relative_to(RAT_PARENT.parents[2])),
                    )
                    rows.append(row)

    rows.sort(key=lambda row: (SPLITS.index(row["split"]), SUPPORTS.index(row["support"])))
    if len(rows) != len(cases) * 6 or len(curves) != len(cases) * 21:
        raise ValueError("Incomplete comparison")
    write_csv(RESULTS / "ACHILLES_SOFT_VS_CEBRA_TEMPERATURE_COMPARISON.csv", rows)
    write_csv(RESULTS / "ACHILLES_SOFT_VS_CEBRA_NATIVE_LOSS_EVOLUTION.csv", curves)
    print(f"Comparison rows: {len(rows)}. Native loss rows: {len(curves)}.")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
