"""Run Achilles-only Figure 2c fits with the unmodified CEBRA 0.5.0 sampler.

The campaign uses the existing frozen Figure 2c rows and shuffle maps, writes to
results/figura_2/storico_2026-10-28/2c/Achilles_CEBRA_sample, and never reads or changes
the trial-safe campaign outputs.
"""
from __future__ import annotations

import csv
import argparse
import gc
import hashlib
import json
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cebra
import numpy as np
import torch
from cebra.data.single_session import ContinuousDataLoader
from cebra.distributions.continuous import TimedeltaDistribution
from cebra.integrations.sklearn.cebra import _init_loader
from cebra.integrations.sklearn.dataset import SklearnDataset

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from prepare_data import DEFAULT_OUTPUT, _check_prepared, _read_permutation, sha256

SOURCE_ROOT = DEFAULT_OUTPUT
ROOT = SOURCE_ROOT / "Achilles_CEBRA_sample"
RAT = "achilles"
SCOPES = ("split", "full")
CONDITIONS = (
    "position", "direction", "position_direction",
    "position_shuffled", "direction_shuffled", "position_direction_shuffled",
)
SHUFFLED = frozenset(name for name in CONDITIONS if name.endswith("_shuffled"))
SPLITS = {"split": ("train", "valid", "test"), "full": ("full",)}
BASE_CONDITION = {name: name.removesuffix("_shuffled") for name in CONDITIONS}
UPDATES = 10_000
BATCH_SIZE = 512
TIME_DELTA = 10
SEED = 42
EXPECTED_CEBRA = "0.5.0"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_history(path: Path, losses: np.ndarray) -> None:
    temporary = path.with_name(path.stem + ".partial.csv")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("update", "train_loss"))
        writer.writerows((index + 1, float(loss)) for index, loss in enumerate(losses))
    temporary.replace(path)


def archive_history(path: Path) -> Path:
    digest = sha256(path)[:12]
    archive = path.with_name(f"training_history_uncheckpointed_{digest}.csv")
    if archive.exists() and sha256(archive) != sha256(path):
        raise RuntimeError(f"history recovery archive conflict: {archive}")
    if not archive.exists():
        path.replace(archive)
    else:
        path.unlink()
    log_path = path.parent / "RECOVERY_LOG.json"
    entries = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    if not any(item.get("archive") == archive.name for item in entries):
        entries.append({"archive": archive.name, "sha256": digest,
                        "reason": "history existed without a CEBRA checkpoint; fit was rerun"})
        write_json(log_path, entries)
    return archive


def read_rows(scope: str, support: str) -> dict[str, np.ndarray]:
    path = SOURCE_ROOT / "data" / scope / RAT / f"{support}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def condition_labels(behavior: np.ndarray, condition: str) -> tuple[np.ndarray, ...]:
    base = BASE_CONDITION[condition]
    position = np.asarray(behavior[:, 0:1], dtype=np.float32)
    direction = np.asarray(behavior[:, 1:2], dtype=np.float32)
    if base == "position":
        return (position,)
    if base == "direction":
        return (direction,)
    return position, direction


def permutation_for(scope: str, train: dict, condition: str) -> np.ndarray:
    if condition not in SHUFFLED:
        return np.arange(len(train["source_id"]), dtype=np.int64)
    path = SOURCE_ROOT / "permutations" / scope / RAT / f"{condition}.csv"
    return _read_permutation(path, train["source_id"])


def verify_source() -> tuple[dict, dict]:
    manifest_path = SOURCE_ROOT / "data" / "PREPARED.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _check_prepared(SOURCE_ROOT, manifest)
    paths = [manifest_path]
    for scope in SCOPES:
        for support in SPLITS[scope]:
            paths.append(SOURCE_ROOT / "data" / scope / RAT / f"{support}.npz")
        for condition in sorted(SHUFFLED):
            paths.append(SOURCE_ROOT / "permutations" / scope / RAT / f"{condition}.csv")
    source_hashes = {str(path.relative_to(PROJECT)): sha256(path) for path in paths}
    provenance = {
        "source_root": str(SOURCE_ROOT),
        "prepared_manifest_sha256": sha256(manifest_path),
        "rat": RAT,
        "inputs_sha256": source_hashes,
        "soft_fit_source_root": str(SOURCE_ROOT / "fits"),
        "trial_safe_outputs_modified": False,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / "INPUT_PROVENANCE.json", provenance)
    return manifest, provenance


def stock_loader_audit(scope: str, condition: str, train: dict, permutation: np.ndarray) -> dict:
    behavior = train["behavior"][permutation]
    labels = condition_labels(behavior, condition)
    dataset = SklearnDataset(train["neural"], labels, device="cpu")
    loader, _ = _init_loader(
        is_cont=dataset.continuous_index is not None,
        is_disc=dataset.discrete_index is not None,
        is_full=False,
        is_multi=False,
        is_hybrid=False,
        shared_kwargs={"dataset": dataset, "batch_size": BATCH_SIZE, "num_steps": 1},
        extra_kwargs={"time_offsets": TIME_DELTA, "conditional": "time_delta", "delta": None},
    )
    if type(loader) is not ContinuousDataLoader:
        raise RuntimeError(f"unexpected loader: {type(loader).__name__}")
    if type(loader.distribution) is not TimedeltaDistribution:
        raise RuntimeError(f"unexpected distribution: {type(loader.distribution).__name__}")
    continuous = dataset.continuous_index.detach().cpu().numpy()
    expected = np.zeros_like(continuous)
    expected[TIME_DELTA:] = continuous[TIME_DELTA:] - continuous[:-TIME_DELTA]
    actual = loader.distribution.time_difference.detach().cpu().numpy()
    if not np.array_equal(actual, expected):
        raise RuntimeError("stock CEBRA time_difference buffer differs from upstream implementation")

    # Boundaries are defined by the concatenated recipient rows given to CEBRA.
    # The label shuffle changes behavior values, not the row-level trial map.
    donor_trial_ids = train["trial_id"]
    crossing = donor_trial_ids[TIME_DELTA:] != donor_trial_ids[:-TIME_DELTA]
    audit = {
        "scope": scope,
        "condition": condition,
        "dataloader": type(loader).__name__,
        "distribution": type(loader.distribution).__name__,
        "conditional": "time_delta",
        "time_delta_bins": TIME_DELTA,
        "continuous_index_dtype": str(dataset.continuous_index.dtype),
        "continuous_index_shape": list(dataset.continuous_index.shape),
        "fit_label_arrays": [{"dtype": str(label.dtype), "shape": list(label.shape)} for label in labels],
        "stock_difference_pool_size": int(len(actual)),
        "zero_placeholder_count_at_start": TIME_DELTA,
        "nonzero_pair_count": int(len(actual) - TIME_DELTA),
        "cross_trial_label_differences_in_pool": int(crossing.sum()),
        "within_trial_label_differences_in_pool": int((~crossing).sum()),
        "full_difference_buffer_matches_installed_cebra": True,
        "stock_sampling_semantics": (
            "Uniform references and negatives from the concatenated dataset; independently draw a "
            "uniform time_delta displacement index over all N entries (including first ten zeros), "
            "add it to each reference label, then nearest-neighbor search over the full label index."
        ),
        "trial_constraints": "none; stock CEBRA SklearnDataset and sampler are used",
        "neural_windows_can_cross_internal_trial_boundaries": True,
    }
    return audit


def campaign_preflight() -> dict:
    if cebra.__version__ != EXPECTED_CEBRA:
        raise RuntimeError(f"expected CEBRA {EXPECTED_CEBRA}, found {cebra.__version__}")
    audits = {}
    source_hashes = {}
    for scope in SCOPES:
        train = read_rows(scope, "train" if scope == "split" else "full")
        for condition in CONDITIONS:
            permutation = permutation_for(scope, train, condition)
            key = f"{scope}/{RAT}/{condition}"
            audits[key] = stock_loader_audit(scope, condition, train, permutation)
            if condition in SHUFFLED:
                source_hashes[f"permutations/{scope}/{RAT}/{condition}.csv"] = sha256(
                    SOURCE_ROOT / "permutations" / scope / RAT / f"{condition}.csv"
                )
    summary = {
        "status": "pass",
        "cebra_version": cebra.__version__,
        "torch_version": torch.__version__,
        "rat": RAT,
        "scope_conditions": len(audits),
        "trial_safe": False,
        "source_hashes": source_hashes,
        "records": audits,
    }
    write_json(ROOT / "STOCK_SAMPLER_AUDIT.json", summary)
    return summary


def input_signature(scope: str, condition: str, train: dict, permutation: np.ndarray,
                    provenance: dict, code_hash: str) -> str:
    config = {
        "scope": scope, "rat": RAT, "condition": condition,
        "updates": UPDATES, "batch_size": BATCH_SIZE, "time_delta": TIME_DELTA,
        "seed": SEED, "cebra_version": cebra.__version__,
        "output_dimension": 3, "architecture": "offset10-model",
        "sampler": "unmodified CEBRA ContinuousDataLoader/TimedeltaDistribution",
        "source_hashes": provenance["inputs_sha256"],
        "permutation_sha256": (None if condition not in SHUFFLED else sha256(
            SOURCE_ROOT / "permutations" / scope / RAT / f"{condition}.csv")),
        "code_sha256": code_hash,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def export_embedding(path: Path, model, data: dict, condition: str,
                     fit_behavior: np.ndarray, target_source_id: np.ndarray) -> None:
    # Plain upstream CEBRA.transform: no trial IDs or custom window adapter.
    embedding = np.asarray(model.transform(data["neural"]), dtype=np.float32)
    if embedding.shape != (len(data["source_id"]), 3) or not np.isfinite(embedding).all():
        raise ValueError(f"invalid CEBRA embedding: {path} {embedding.shape}")
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError(f"zero embedding vector: {path}")
    target = np.concatenate(condition_labels(fit_behavior, condition), axis=1).astype(np.float32)
    temporary = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(
        temporary,
        embedding=embedding,
        embedding_unit=embedding / norm,
        true_position=data["behavior"][:, 0],
        true_direction=data["behavior"][:, 1].astype(np.int64),
        training_target=target,
        source_id=data["source_id"],
        trial_id=data["trial_id"],
        time_id=data["time_id"],
        target_source_id=target_source_id,
    )
    temporary.replace(path)


def verify_completed_fit(output: Path, signature: str) -> dict | None:
    manifest_path = output / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("signature") != signature:
        raise RuntimeError(f"fit signature conflict: {output}")
    for name, digest in manifest.get("artifacts", {}).items():
        path = output / name
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f"completed artifact hash mismatch: {path}")
    return manifest


def fit_one(scope: str, condition: str, provenance: dict, code_hash: str) -> str:
    output = ROOT / "fits" / scope / RAT / "cebra_cnn" / condition
    output.mkdir(parents=True, exist_ok=True)
    train_support = "train" if scope == "split" else "full"
    datasets = {support: read_rows(scope, support) for support in SPLITS[scope]}
    train = datasets[train_support]
    permutation = permutation_for(scope, train, condition)
    fit_behavior = train["behavior"][permutation]
    labels = condition_labels(fit_behavior, condition)
    signature = input_signature(scope, condition, train, permutation, provenance, code_hash)

    completed = verify_completed_fit(output, signature)
    if completed is not None:
        return "reused"

    intent_path = output / "fit_intent.json"
    intent = {"signature": signature, "scope": scope, "rat": RAT, "condition": condition,
              "created": now(), "sampler": "stock CEBRA 0.5.0; no trial boundaries passed"}
    if intent_path.exists():
        if json.loads(intent_path.read_text(encoding="utf-8")).get("signature") != signature:
            raise RuntimeError(f"incomplete fit signature conflict: {output}")
    else:
        if any((output / name).exists() for name in ("checkpoint.pt", "training_history.csv")):
            raise RuntimeError(f"incomplete artifacts without a matching fit intent: {output}")
        write_json(intent_path, intent)

    checkpoint = output / "checkpoint.pt"
    history_path = output / "training_history.csv"
    started = time.monotonic()
    model = None
    if checkpoint.exists():
        model = cebra.CEBRA.load(str(checkpoint), weights_only=False)
        losses = np.asarray(model.state_dict_.get("loss", ()), dtype=np.float64)
        if len(losses) != UPDATES or not np.isfinite(losses).all():
            raise RuntimeError(f"checkpoint does not contain {UPDATES} finite losses: {checkpoint}")
        if history_path.exists():
            with history_path.open(newline="", encoding="utf-8") as stream:
                history = list(csv.DictReader(stream))
            saved_losses = np.asarray([float(row["train_loss"]) for row in history], dtype=np.float64)
            if len(saved_losses) != UPDATES or not np.array_equal(saved_losses, losses):
                archive_history(history_path)
                write_history(history_path, losses)
        else:
            write_history(history_path, losses)
    elif history_path.exists():
        # A history without its checkpoint cannot restore the fitted encoder.
        # Retain that trace and rerun this one fit from its recorded intent.
        archive_history(history_path)

    if model is None:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        model = cebra.CEBRA(
            model_architecture="offset10-model",
            num_hidden_units=32,
            output_dimension=3,
            batch_size=BATCH_SIZE,
            learning_rate=3e-4,
            temperature=1.0,
            temperature_mode="constant",
            optimizer="adam",
            criterion="infonce",
            distance="cosine",
            conditional="time_delta",
            time_offsets=TIME_DELTA,
            max_iterations=UPDATES,
            device="cuda_if_available",
            verbose=False,
        )
        # Stock CEBRA fit: deliberately no trial_ids argument and no adapter.
        model.fit(train["neural"], *labels)
        losses = np.asarray(model.state_dict_["loss"], dtype=np.float64)
        if len(losses) != UPDATES or not np.isfinite(losses).all():
            raise RuntimeError(f"CEBRA did not produce {UPDATES} finite losses")
        checkpoint_partial = output / "checkpoint.partial.pt"
        model.save(str(checkpoint_partial))
        checkpoint_partial.replace(checkpoint)
        write_history(history_path, losses)

    supports = {name: dataset for name, dataset in datasets.items()}
    for support, data in supports.items():
        if support == train_support:
            target_behavior = fit_behavior
            target_source_id = train["source_id"][permutation]
        else:
            target_behavior = data["behavior"]
            target_source_id = data["source_id"]
        export_embedding(output / f"{support}_embedding.npz", model, data, condition,
                         target_behavior, target_source_id)

    sampler_record = next(
        row for row in json.loads((ROOT / "STOCK_SAMPLER_AUDIT.json").read_text(encoding="utf-8"))["records"].values()
        if row["scope"] == scope and row["condition"] == condition
    )
    duration = time.monotonic() - started
    manifest = {
        "signature": signature,
        "scope": scope,
        "rat": RAT,
        "model": "cebra_cnn",
        "condition": condition,
        "seed": SEED,
        "embedding_dimension": 3,
        "updates": UPDATES,
        "batch_size": BATCH_SIZE,
        "learning_rate": 3e-4,
        "temperature": 1.0,
        "architecture": "offset10-model",
        "hidden_units": 32,
        "criterion": "infonce",
        "distance": "cosine",
        "optimizer": "adam",
        "window_offsets": list(range(-5, 5)),
        "window_rule": "stock SklearnDataset; clamp only at full array edges, windows may cross trial borders",
        "cebra_version": cebra.__version__,
        "torch_version": torch.__version__,
        "device": str(model.device_),
        "fit_settings": {
            "labels_passed_to_fit": ["position"] if BASE_CONDITION[condition] == "position" else
                                    (["direction"] if BASE_CONDITION[condition] == "direction" else
                                     ["position", "direction"]),
            "all_labels_dtype": "float32",
            "all_labels_shapes": [list(label.shape) for label in labels],
            "effective_dataloader": "ContinuousDataLoader",
            "effective_distribution": "TimedeltaDistribution",
            "conditional": "time_delta",
            "time_offset_bins": TIME_DELTA,
            "sampler": "unmodified stock CEBRA 0.5.0",
            "trial_ids_passed_to_fit": False,
            "trial_safe": False,
            "sampler_audit": sampler_record,
            "shuffle": "shared saved permutation applied to fit labels" if condition in SHUFFLED else "none",
            "global_rng_seed": SEED,
            "reproducibility_note": (
                "Python/NumPy/Torch global RNGs are seeded to 42. CEBRA 0.5.0 creates an internal "
                "torch.Generator for the stock sampler using generator.seed(), so sampler draws are "
                "not guaranteed to be identical across reruns."
            ),
            "fit_data_sha256": sha256(SOURCE_ROOT / "data" / scope / RAT / f"{train_support}.npz"),
            "shuffle_map_sha256": None if condition not in SHUFFLED else sha256(
                SOURCE_ROOT / "permutations" / scope / RAT / f"{condition}.csv"),
        },
        "duration_seconds": duration,
        "artifacts": {},
    }
    for path in output.iterdir():
        if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".tmp"):
            manifest["artifacts"][path.name] = sha256(path)
    write_json(output / "manifest.json", manifest)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "completed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true",
                        help="verify stock loader, labels and frozen inputs without training")
    args = parser.parse_args()
    if cebra.__version__ != EXPECTED_CEBRA:
        raise RuntimeError(f"campaign requires CEBRA {EXPECTED_CEBRA}, found {cebra.__version__}")
    _, provenance = verify_source()
    audit = campaign_preflight()
    if args.preflight_only:
        print(json.dumps({"status": "preflight_pass", "root": str(ROOT),
                          "records": audit["scope_conditions"],
                          "sampler": "stock CEBRA 0.5.0; trial_safe=false"}, indent=2), flush=True)
        return
    code_hash = sha256(Path(__file__))
    combos = [(scope, condition) for scope in SCOPES for condition in CONDITIONS]
    state_path = ROOT / "CAMPAIGN_STATE.json"
    state = {
        "status": "running", "rat": RAT, "sampler": "stock CEBRA 0.5.0; non-trial-safe",
        "total": len(combos), "done": 0, "current": None,
        "scopes": list(SCOPES), "conditions": list(CONDITIONS),
        "started": now(), "source_manifest_sha256": provenance["prepared_manifest_sha256"],
    }
    write_json(state_path, state)
    try:
        for scope, condition in combos:
            state["current"] = {"scope": scope, "rat": RAT, "condition": condition}
            write_json(state_path, state)
            print(f"START {scope} {RAT} {condition}", flush=True)
            result = fit_one(scope, condition, provenance, code_hash)
            state["done"] += 1
            print(f"{result.upper()} {scope} {RAT} {condition}", flush=True)
            write_json(state_path, state)
        state.update(status="complete", current=None, finished=now(), sampler_preflight=audit["status"])
        write_json(state_path, state)
        print(f"CAMPAIGN_COMPLETE {ROOT}", flush=True)
    except Exception as error:
        state.update(status="error", current=state.get("current"), error=str(error), traceback=traceback.format_exc())
        write_json(state_path, state)
        raise


if __name__ == "__main__":
    main()
