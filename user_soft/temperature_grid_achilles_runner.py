"""Achilles Soft temperature grid using the Figure 2C trial-safe method.

Default invocation prepares a sealed plan and checks inputs, without training.
Use --execute to run/resume the 108 cells. No plot generation is included.
"""
from __future__ import annotations

import argparse
import csv
import gc
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from codice.figura_2c_trial_safe import soft_trial_safe as trial_soft
from codice.figura_2c_trial_safe.prepare_data import _read_permutation
from cebra_replica.audit_soft_spherical_geometry import geometry
from . import monkey_data, rat_runner, transformer_runner
from .data import config_hash, eligible_centers, sha256
from .fig1e_ed4_6seed_runner import atomic_json
from .loss import evaluate_soft, fit_distance_scales


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/parameter_optimization/temperature"
RAT_PARENT = ROOT / "results/figura_2/storico_2026-10-28/2c"
SUBJECTS = ("achilles",)
TARGETS = ("position", "direction", "position_direction")
CONDITIONS = dict(position="Position", direction="Direction", position_direction="Position+Direction")
ARCHITECTURES = ("cnn", "transformer")
EMBEDDING_TEMPERATURES = (1.0, 0.5, 2.0)
METADATA_TEMPERATURES = (0.5, 0.1, 1.0)
SEED = 42
UPDATES = 10000


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def temperature_tag(value):
    return f"{value:g}".replace(".", "p")


def cell_id(config):
    role = "shuffle" if config["shuffle"] else "observed"
    return (f"{config['subject']}/{config['target']}/{config['architecture']}/{role}/"
            f"embedding_{temperature_tag(config['embedding_temperature'])}"
            f"_target_{temperature_tag(config['metadata_temperature'])}/seed_{SEED}")


def configurations():
    # Complete the reference temperature first, then its two-sided neighbours.
    for temperature, metadata_temperature, subject, target, shuffle, architecture in itertools.product(
            EMBEDDING_TEMPERATURES, METADATA_TEMPERATURES, SUBJECTS, TARGETS, (False, True), ARCHITECTURES):
        config = dict(subject=subject, target=target, shuffle=shuffle, architecture=architecture,
                   model_architecture="offset10-model" if architecture == "cnn" else "TemporalTransformerEncoder",
                   output_dimension=3,
                   version="soft_v1_stable", seed=SEED, fold=0 if subject == "achilles" else None,
                   batch_size=512, learning_rate=3e-4, optimizer="Adam", betas=[0.9, 0.999],
                   eps=1e-8, weight_decay=0.0, max_updates=UPDATES,
                   embedding_temperature=temperature, metadata_temperature=metadata_temperature,
                   metadata_specs=trial_soft._specs(CONDITIONS[target]),
                   input_policy="Figure2C_trial_safe_shift_window_inside_each_trial",
                   window_offsets=list(range(-5, 5)), time_bin_ms=25 if subject == "achilles" else 1,
                   sampler="uniform_original_train_bins_with_replacement",
                   cross_trial_candidates=True, diagonal_excluded=True,
                   early_stopping=False, selection="fixed_terminal_checkpoint",
                   temporal_target=False, checkpoint_interval=500,
                   validation_role="diagnostics_only_no_model_or_temperature_selection",
                   test_role="held_out_export_and_descriptive_evaluation_only")
        if architecture == "cnn":
            config["hidden_units"] = 32
        else:
            config["transformer_settings"] = dict(transformer_runner.ARCHITECTURE)
        yield config


def read_subject(subject, splits):
    result = {}
    if subject == "achilles":
        for split in splits:
            source = RAT_PARENT / "data/split/achilles" / f"{split}.npz"
            with np.load(source, allow_pickle=False) as archive:
                raw = {key: archive[key].copy() for key in archive.files}
            result[split] = dict(neural=raw["neural"], position=raw["behavior"][:, :1],
                                 direction=raw["behavior"][:, 1].astype(np.int64),
                                 **{k: raw[k] for k in ("source_id", "trial_id", "time_id")},
                                 provenance=dict(path=str(source), sha256=sha256(source), split=split))
    else:
        monkey_rows = (monkey_data.load_train_validation(ROOT, "active")
                       if set(splits) == {"train", "valid"} else
                       {split: monkey_data.load_test_for_export(ROOT, "active") for split in splits})
        for split, raw in monkey_rows.items():
            result[split] = dict(neural=raw.neural, position=raw.position_xy,
                                 direction=raw.direction,
                                 **{k: getattr(raw, k) for k in ("source_id", "trial_id", "time_id")},
                                 provenance=raw.provenance)
    for split, rows in result.items():
        n = len(rows["neural"])
        assert all(len(rows[k]) == n for k in ("position", "direction", "source_id", "trial_id", "time_id"))
        assert len(np.unique(rows["source_id"])) == n
        assert np.isfinite(rows["neural"]).all() and np.isfinite(rows["position"]).all()
        starts = np.r_[0, np.flatnonzero(np.diff(rows["trial_id"]) != 0) + 1]
        stops = np.r_[starts[1:], n]
        assert len(np.unique(rows["trial_id"][starts])) == len(starts)
        trials = []
        for start, stop in zip(starts, stops):
            assert stop - start >= 10
            assert np.all(np.diff(rows["time_id"][start:stop]) == 1)
            assert np.all(np.diff(rows["source_id"][start:stop]) == 1)
            trials.append({key: rows[key][start:stop] for key in ("neural", "position", "direction")})
        rows["prepared"] = trial_soft.prepare_trials(trials, "Position+Direction")
        rows["valid_mask"] = np.zeros(n, dtype=bool)
        valid = eligible_centers(SimpleNamespace(**{k: rows[k] for k in ("neural", "trial_id", "time_id")},
                                                session_id=np.zeros(n, dtype=np.int64)))
        rows["valid_mask"][valid] = True
        # Every support stays inside its source trial, including the shifted edge windows.
        assert len(rows["prepared"]["windows"]) == n
    for a, b in itertools.combinations(result, 2):
        assert not np.intersect1d(result[a]["source_id"], result[b]["source_id"]).size
        assert not np.intersect1d(result[a]["trial_id"], result[b]["trial_id"]).size
    return result


def permutation_for(subject, target, train):
    if subject == "achilles":
        source = RAT_PARENT / "permutations/split/achilles" / f"{target}_shuffled.csv"
        permutation = _read_permutation(source, train["source_id"])
        provenance = dict(policy="reuse_exact_Figure2C_condition_permutation", source=str(source), sha256=sha256(source))
    else:
        permutation = np.random.default_rng(SEED + 10000).permutation(len(train["source_id"]))
        provenance = dict(policy="existing_monkey_TRAIN_joint_row_shuffle", shuffle_seed=SEED + 10000)
    assert np.array_equal(np.sort(permutation), np.arange(len(permutation)))
    path = OUTPUT / subject / "shared" / f"{target}_TRAIN_PERMUTATION.npz"
    arrays = dict(permutation=permutation, recipient_source_id=train["source_id"],
                  donor_source_id=train["source_id"][permutation],
                  recipient_trial_id=train["trial_id"], donor_trial_id=train["trial_id"][permutation])
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            assert all(np.array_equal(stored[k], value) for k, value in arrays.items())
    else:
        save_npz(path, **arrays)
    return permutation, dict(**provenance, saved_path=str(path), saved_sha256=sha256(path))


def metadata_for(rows, config, permutation=None):
    result = {spec["key"]: rows["prepared"][spec["key"]] for spec in config["metadata_specs"]}
    if permutation is not None:
        indices = torch.from_numpy(permutation)
        result = {key: value[indices] for key, value in result.items()}
    return result


def make_plan():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = {subject: read_subject(subject, ("train", "valid")) for subject in SUBJECTS}
    inputs, permutations = {}, {}
    for subject, splits in datasets.items():
        inputs[subject] = {split: dict(provenance=rows["provenance"], rows=len(rows["neural"]),
            trials=len(np.unique(rows["trial_id"])), strict_interior_rows=int(rows["valid_mask"].sum()),
            source_id_sha256=config_hash(rows["source_id"].tolist())) for split, rows in splits.items()}
        permutations[subject] = {}
        for target in TARGETS:
            _, permutations[subject][target] = permutation_for(subject, target, splits["train"])
    sources = {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), Path(trial_soft.__file__),
        Path(monkey_data.__file__), Path(transformer_runner.__file__),
        Path(transformer_runner.__file__).with_name("recovered_encoders.py"),
        ROOT / "user_soft/loss.py", ROOT / "user_soft/legacy_infonce.py",
        ROOT / "user_soft/legacy_batch_similarity.py", ROOT / "user_soft/data.py"]}
    sources["parent_training_sources"] = rat_runner.sources()
    sources["transformer_training_sources"] = transformer_runner.sources()
    configs = list(configurations())
    assert len(configs) == len({cell_id(c) for c in configs}) == 108
    plan = dict(configurations=configs, planned_cells=len(configs), sources=sources, inputs=inputs,
                permutations=permutations, embedding_temperatures=list(EMBEDDING_TEMPERATURES),
                metadata_temperatures=list(METADATA_TEMPERATURES), architectures=list(ARCHITECTURES), no_plots=True,
                scope="Achilles-only Figure2C trial-safe Soft temperature grid; fold0 held-out split",
                joint_target="normalized position distance and categorical direction distance, equal weights 0.5/0.5",
                split_policy="Achilles official fold0 train/valid/test; validation retained as diagnostic",
                baseline_reuse="CNN embedding=1,target=0.5 cells only after exact Figure2C data/target/config/hash checks; Transformer baseline is trained in this grid")
    plan["signature"] = config_hash(plan)
    path = OUTPUT / "GRID_PLAN.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != plan:
            state_path = OUTPUT / "GRID_STATE.json"
            completed_fit = any(OUTPUT.glob("achilles/**/FIT_MANIFEST.json"))
            if state_path.exists() or completed_fit:
                raise RuntimeError("Sealed plan changed after fitting began; refusing overwrite")
            atomic_json(path, plan)
    else:
        atomic_json(path, plan)
    return plan, datasets


def baseline_checkpoint(config, train, metadata, scales):
    if (config["subject"] != "achilles" or config["architecture"] != "cnn"
            or (config["embedding_temperature"], config["metadata_temperature"]) != (1.0, 0.5)):
        return None
    condition = config["target"] + ("_shuffled" if config["shuffle"] else "")
    folder = RAT_PARENT / "fits/split/achilles/soft_stable_cnn" / condition
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = folder / "checkpoint.pt"
    assert sha256(path) == manifest["artifacts"]["checkpoint.pt"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    old = saved["config"]
    assert saved["step"] == len(saved["losses"]) == UPDATES
    wanted = {"windows", "trial_index", "bin_index", *metadata}
    data = {key: value for key, value in train["prepared"].items() if key in wanted}
    assert old["data_sha256"] == trial_soft._data_hash(data, metadata), "Reference training input/target mismatch"
    for key, value in dict(architecture="cnn", n_features=120, embedding_dim=3, batch_size=512,
                           learning_rate=3e-4, seed=SEED, temperature=1.0, metadata_temperature=0.5,
                           condition=CONDITIONS[config["target"]], specs=config["metadata_specs"]).items():
        assert old[key] == value, f"Baseline config mismatch: {key}"
    assert saved["scales"]["scales"] == scales["scales"]
    return saved, dict(path=str(path), sha256=sha256(path), parent_manifest_sha256=sha256(folder / "manifest.json"),
                      policy="exact frozen Figure2C training inputs, targets and scientific settings verified")


def diagnostic(model, windows, metadata, config, scales, indices):
    with torch.no_grad():
        z = trial_soft._encode(model, windows[indices])
        batch = {key: value[indices] for key, value in metadata.items()}
        result = evaluate_soft(z, batch, config["metadata_specs"], scales=scales,
                               temperature=config["embedding_temperature"],
                               metadata_temperature=config["metadata_temperature"])
    stats = result.diagnostics()
    entropy = stats["Q_entropy_mean"]
    baseline = math.log(config["batch_size"] - 1)
    return dict(loss=float(result.loss), target_entropy=entropy,
                kl_gap=float(result.loss) - entropy, uniform_baseline=baseline,
                **stats)


def spherical_coverage(embedding, latitude_bins=12, longitude_bins=24, pair_count=50000):
    """Equal-area S2 occupancy and sampled angular distances for unit embeddings."""
    z = np.asarray(embedding, dtype=np.float64)
    norms = np.linalg.norm(z, axis=1)
    if z.ndim != 2 or z.shape[1] != 3 or len(z) < 2 or np.any(norms <= 1e-12):
        raise ValueError("Spherical coverage requires at least two nonzero 3D embeddings")
    unit = z / norms[:, None]
    n_bins = latitude_bins * longitude_bins
    vertical = np.clip(unit[:, 2], -1., 1.)
    azimuth = np.mod(np.arctan2(unit[:, 1], unit[:, 0]), 2 * np.pi)
    vertical_bin = np.minimum(((vertical + 1.) * .5 * latitude_bins).astype(np.int64), latitude_bins - 1)
    azimuth_bin = np.minimum((azimuth * longitude_bins / (2 * np.pi)).astype(np.int64), longitude_bins - 1)
    counts = np.bincount(vertical_bin * longitude_bins + azimuth_bin, minlength=n_bins)
    probabilities = counts[counts > 0] / len(unit)
    entropy = float(-(probabilities * np.log(probabilities)).sum())
    occupied = int(np.count_nonzero(counts))
    expected_uniform_occupancy = float(1. - (1. - 1. / n_bins) ** len(unit))

    rng = np.random.default_rng(20261118)
    count = min(pair_count, max(10000, len(unit) * 5))
    left = rng.integers(len(unit), size=count)
    right = rng.integers(len(unit), size=count)
    same = left == right
    right[same] = (right[same] + 1) % len(unit)
    pair_cosines = np.einsum("ij,ij->i", unit[left], unit[right])
    return dict(equal_area_grid_shape=[latitude_bins, longitude_bins], equal_area_bins=n_bins,
                equal_area_occupied_bins=occupied, equal_area_occupancy_fraction=occupied / n_bins,
                equal_area_expected_uniform_occupancy_fraction=expected_uniform_occupancy,
                equal_area_occupancy_over_uniform_expectation=occupied / n_bins / max(expected_uniform_occupancy, 1e-12),
                equal_area_entropy_nats=entropy, equal_area_entropy_fraction=entropy / math.log(n_bins),
                equal_area_entropy_effective_bins=float(np.exp(entropy)),
                pairwise_cosine_sample_count=count,
                pairwise_cosine_q05=float(np.quantile(pair_cosines, .05)),
                pairwise_cosine_median=float(np.median(pair_cosines)),
                pairwise_cosine_q95=float(np.quantile(pair_cosines, .95)),
                near_antipodal_pair_fraction_cos_le_minus_0p9=float(np.mean(pair_cosines <= -.9)),
                uniform_sphere_reference_near_antipodal_fraction=0.05)


def fit_cell(folder, config, data, permutation, plan_signature, device, progress):
    metadata = metadata_for(data["train"], config, permutation if config["shuffle"] else None)
    scales = fit_distance_scales(metadata, config["metadata_specs"], split="train",
                                 source_ids=data["train"]["source_id"])
    signature = config_hash(dict(plan=plan_signature, config=config, scales=scales))
    record_path, checkpoint = folder / "FIT_MANIFEST.json", folder / "checkpoint.pt"
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        assert record["signature"] == signature
        path = Path(record["checkpoint_path"])
        assert sha256(path) == record["checkpoint_sha256"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = trial_soft.make_model(config["architecture"], data["train"]["neural"].shape[1], 3, device)
        model.load_state_dict(saved["model"])
        return model, scales, record
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "config.json", config)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = trial_soft.make_model(config["architecture"], data["train"]["neural"].shape[1], 3, device)
    reference = baseline_checkpoint(config, data["train"], metadata, scales)
    if reference is not None:
        saved, reused = reference
        model.load_state_dict(saved["model"])
        record = dict(signature=signature, config=config, scales=scales, updates=UPDATES,
            new_optimizer_updates=0, checkpoint_path=reused["path"], checkpoint_sha256=reused["sha256"],
            reuse=reused, history_first=float(saved["losses"][0]), history_last100_mean=float(np.mean(saved["losses"][-100:])),
            device=torch.cuda.get_device_name(device), python=sys.executable)
        write_csv(folder / "training_history.csv", [dict(update=i+1, train_loss=float(loss)) for i, loss in enumerate(saved["losses"])])
        atomic_json(record_path, record)
        progress(UPDATES, record["history_last100_mean"], reused=True)
        return model, scales, record
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                  betas=tuple(config["betas"]), eps=config["eps"], weight_decay=0.)
    generator = torch.Generator().manual_seed(SEED)
    step, losses, diagnostics, elapsed = 0, [], [], 0.
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["signature"] == signature
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator"]); torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        step, losses, diagnostics, elapsed = saved["step"], saved["losses"], saved["diagnostics"], saved["seconds"]
    windows = {split: rows["prepared"]["windows"].to(device) for split, rows in data.items() if split != "test"}
    values = {"train": {k: v.to(device) for k, v in metadata.items()},
              "valid": {k: v.to(device) for k, v in metadata_for(data["valid"], config).items()}}
    evaluation_generator = torch.Generator().manual_seed(SEED + 20000)
    evaluation_indices = {split: torch.randint(len(windows[split]), (512,), generator=evaluation_generator).to(device)
                          for split in ("train", "valid")}
    started, initial_step = time.perf_counter(), step

    def commit():
        torch.cuda.synchronize()
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
            generator=generator.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
            step=step, losses=losses, diagnostics=diagnostics, config=config, scales=scales,
            seconds=elapsed + time.perf_counter() - started), temporary)
        temporary.replace(checkpoint)

    if not checkpoint.exists():
        commit()
    model.train()
    while step < UPDATES:
        indices = torch.randint(len(windows["train"]), (512,), generator=generator).to(device)
        optimizer.zero_grad(set_to_none=True)
        z = trial_soft._encode(model, windows["train"][indices])
        batch = {k: v[indices] for k, v in values["train"].items()}
        result = evaluate_soft(z, batch, config["metadata_specs"], scales=scales,
                               temperature=config["embedding_temperature"], metadata_temperature=config["metadata_temperature"])
        result.loss.backward()
        if not torch.isfinite(result.loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite training loss/gradient")
        optimizer.step(); step += 1; losses.append(float(result.loss.detach()))
        if step % 500 == 0:
            model.eval()
            diagnostics.append(dict(update=step, **{split: diagnostic(model, windows[split], values[split], config, scales,
                evaluation_indices[split]) for split in ("train", "valid")}))
            model.train(); commit(); progress(step, losses[-1])
    record = dict(signature=signature, config=config, scales=scales, updates=step,
        new_optimizer_updates_this_attempt=step-initial_step, new_optimizer_updates=UPDATES,
        checkpoint_path=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
        history_first=losses[0], history_last100_mean=float(np.mean(losses[-100:])),
        fit_seconds=elapsed+time.perf_counter()-started, device=torch.cuda.get_device_name(device),
        python=sys.executable, torch_version=str(torch.__version__))
    write_csv(folder / "training_history.csv", [dict(update=i+1, train_loss=loss) for i, loss in enumerate(losses)])
    atomic_json(folder / "TRAIN_VALID_DIAGNOSTICS.json", diagnostics)
    atomic_json(record_path, record)
    return model, scales, record


def export_and_measure(folder, config, model, scales, datasets, permutation):
    device = next(model.parameters()).device
    model.eval()
    arrays, geometry_rows, loss_rows = {}, [], []
    generator = torch.Generator().manual_seed(SEED + 20000)
    for split in ("train", "valid", "test"):
        data = datasets[split]
        windows = data["prepared"]["windows"]
        with torch.no_grad():
            parts = [trial_soft._encode(model, windows[start:start+512].to(device)).cpu().numpy()
                     for start in range(0, len(windows), 512)]
        embedding = np.concatenate(parts)
        assert embedding.shape == (len(windows), 3) and np.isfinite(embedding).all()
        assert np.allclose(np.linalg.norm(embedding, axis=1), 1., atol=2e-5)
        arrays[split] = embedding
        payload = {key: data[key] for key in ("position", "direction", "source_id", "trial_id", "time_id", "valid_mask")}
        save_npz(folder / f"{split}_embedding.npz", embedding=embedding, embedding_unit=embedding,
                 **payload, split=np.asarray(split), seed=np.asarray(SEED))
        for support, mask in (("all_exported_bins", np.ones(len(embedding), dtype=bool)),
                              ("strict_trial_interior", data["valid_mask"])):
            geometry_rows.append(dict(split=split, support=support, **geometry(embedding[mask]),
                                      **spherical_coverage(embedding[mask])))
        indices = torch.randint(len(windows), (512,), generator=generator)
        metadata = metadata_for(data, config, permutation if split == "train" and config["shuffle"] else None)
        with torch.no_grad():
            result = evaluate_soft(torch.as_tensor(embedding[indices]), {k: v[indices] for k, v in metadata.items()},
                                   config["metadata_specs"], scales=scales,
                                   temperature=config["embedding_temperature"], metadata_temperature=config["metadata_temperature"])
        details = result.diagnostics()
        loss_rows.append(dict(split=split, target="actual_training_shuffle" if split == "train" and config["shuffle"] else "original_labels",
            loss=float(result.loss), target_entropy=details["Q_entropy_mean"],
            kl_gap=float(result.loss)-details["Q_entropy_mean"], uniform_baseline=math.log(511), **details))
    atomic_json(folder / "GEOMETRY.json", geometry_rows)
    atomic_json(folder / "FIXED_BATCH_LOSS_DIAGNOSTICS.json", loss_rows)

    # Same frozen cosine kNN36 as the existing demo; no decoder or temperature selection on TEST.
    from sklearn import config_context
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score
    from threadpoolctl import threadpool_limits
    train = datasets["train"]
    train_mask = train["valid_mask"]
    fit_x, fit_p, fit_d = arrays["train"][train_mask], train["position"][train_mask], train["direction"][train_mask]
    scores = []
    with threadpool_limits(limits=2), config_context(working_memory=128):
        decoder = NearestNeighbors(n_neighbors=36, metric="cosine", n_jobs=2).fit(fit_x)
        for split in ("valid", "test"):
            data = datasets[split]
            keep = np.flatnonzero(data["valid_mask"])
            p_predictions, d_predictions = [], []
            for start in range(0, len(keep), 256):
                neighbors = decoder.kneighbors(arrays[split][keep[start:start+256]], return_distance=False)
                p_predictions.append(fit_p[neighbors].mean(axis=1))
                d_predictions.append(np.asarray([np.bincount(fit_d[ix]).argmax() for ix in neighbors]))
            p_pred, d_pred = np.concatenate(p_predictions), np.concatenate(d_predictions)
            error = np.linalg.norm(p_pred-data["position"][keep], axis=1)
            scores.append(dict(split=split, decoder="cosine_knn36", rows=len(keep),
                position_r2=float(r2_score(data["position"][keep], p_pred)),
                position_median_euclidean_error_native_units=float(np.median(error)),
                position_error_unit="metres" if config["subject"] == "achilles" else "native_source_XY_units",
                direction_accuracy=float(accuracy_score(data["direction"][keep], d_pred)),
                direction_balanced_accuracy=float(balanced_accuracy_score(data["direction"][keep], d_pred))))
            save_npz(folder / f"{split}_DECODING.npz", source_id=data["source_id"][keep],
                position_prediction=p_pred, direction_prediction=d_pred,
                position=data["position"][keep], direction=data["direction"][keep])
    atomic_json(folder / "DECODING.json", scores)
    return dict(geometry=geometry_rows, loss_diagnostics=loss_rows, decoding=scores)


def aggregate(state):
    records = []
    sparsity_records = []
    for entry in state["records"].values():
        if entry.get("status") != "complete":
            continue
        folder = Path(entry["folder"])
        config = entry["config"]
        metrics = json.loads((folder / "METRICS.json").read_text(encoding="utf-8"))
        fit = json.loads((folder / "FIT_MANIFEST.json").read_text(encoding="utf-8"))
        for shape in metrics["geometry"]:
            diagnostic_row = next(d for d in metrics["loss_diagnostics"] if d["split"] == shape["split"])
            sparsity_records.append(dict(subject=config["subject"], target=config["target"],
                architecture=config["architecture"], shuffle=config["shuffle"],
                training_target=("permuted" if config["shuffle"] and shape["split"] == "train" else "original"),
                embedding_temperature=config["embedding_temperature"],
                metadata_temperature=config["metadata_temperature"], seed=SEED,
                output_dimension=3, split=shape["split"], support=shape["support"],
                n=shape["n"], resultant_length=shape["resultant_length"],
                cap95_deg=shape["cap95_radius_deg_about_mean"],
                covariance_effective_rank=shape["covariance_effective_rank"],
                equal_area_grid="12x24", equal_area_occupied_bins=shape["equal_area_occupied_bins"],
                equal_area_bins=shape["equal_area_bins"],
                equal_area_occupancy_fraction=shape["equal_area_occupancy_fraction"],
                equal_area_expected_uniform_occupancy_fraction=shape["equal_area_expected_uniform_occupancy_fraction"],
                equal_area_entropy_fraction=shape["equal_area_entropy_fraction"],
                equal_area_entropy_effective_bins=shape["equal_area_entropy_effective_bins"],
                near_antipodal_pair_fraction=shape["near_antipodal_pair_fraction_cos_le_minus_0p9"],
                uniform_sphere_reference_near_antipodal_fraction=shape["uniform_sphere_reference_near_antipodal_fraction"],
                loss_probe=diagnostic_row["loss"], target_entropy_probe=diagnostic_row["target_entropy"],
                kl_gap_probe=diagnostic_row["kl_gap"]))
        for score in metrics["decoding"]:
            shape = next(g for g in metrics["geometry"] if g["split"] == score["split"] and g["support"] == "strict_trial_interior")
            diagnostic_row = next(d for d in metrics["loss_diagnostics"] if d["split"] == score["split"])
            records.append(dict(subject=config["subject"], target=config["target"], architecture=config["architecture"],
                shuffle=config["shuffle"],
                embedding_temperature=config["embedding_temperature"], metadata_temperature=config["metadata_temperature"],
                seed=SEED, output_dimension=3, training_loss_last100=fit["history_last100_mean"],
                resultant_length=shape["resultant_length"], cap95_deg=shape["cap95_radius_deg_about_mean"],
                equal_area_occupancy=shape["equal_area_occupancy_fraction"],
                equal_area_entropy_fraction=shape["equal_area_entropy_fraction"],
                near_antipodal_pair_fraction=shape["near_antipodal_pair_fraction_cos_le_minus_0p9"],
                covariance_effective_rank=shape["covariance_effective_rank"],
                cross_entropy=diagnostic_row["loss"], target_entropy=diagnostic_row["target_entropy"],
                kl_gap=diagnostic_row["kl_gap"], effective_target_neighbors=diagnostic_row["Q_effective_neighbors_mean"], **score))
    write_csv(OUTPUT / "achilles" / "RESULTS_LONG.csv", records)
    write_csv(OUTPUT / "achilles" / "SPARSITY_BY_TEMPERATURE.csv", sparsity_records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    plan, datasets = make_plan()
    if not args.execute:
        print(json.dumps(dict(status="prepared", cells=len(plan["configurations"]), optimizer_updates=0,
            python=sys.executable, cuda_available=torch.cuda.is_available(), output=str(OUTPUT),
            input_counts=plan["inputs"])), flush=True)
        return
    if Path(sys.executable).resolve() != Path("C:/Users/loren/miniconda3/envs/cebra/python.exe").resolve():
        raise RuntimeError("This study must run in the cebra environment")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refuse implicit CPU fallback")
    state_path = OUTPUT / "GRID_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else dict(records={})
    assert state.get("plan_signature", plan["signature"]) == plan["signature"]
    lock = OUTPUT / "RUNNING.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    planned = len(plan["configurations"])
    state.update(status="running", plan_signature=plan["signature"], pid=os.getpid(),
                 python=sys.executable, device=torch.cuda.get_device_name(0), planned=planned)
    device = torch.device("cuda:0")
    try:
        for config in plan["configurations"]:
            key = cell_id(config)
            folder = OUTPUT / key
            old = state["records"].get(key, {})
            if old.get("status") == "complete":
                for name, digest in old["artifact_hashes"].items():
                    assert sha256(folder / name) == digest
                continue
            train_valid = {s: datasets[config["subject"]][s] for s in ("train", "valid")}
            permutation, permutation_record = permutation_for(config["subject"], config["target"], train_valid["train"])
            state["current"] = dict(id=key, step=0, max_updates=UPDATES, phase="fit")
            state["completed"] = sum(r.get("status") == "complete" for r in state["records"].values())
            atomic_json(state_path, state)
            print(json.dumps(dict(event="cell_start", id=key, completed=state["completed"], total=planned)), flush=True)

            def progress(step, loss, reused=False):
                state["current"].update(step=step, loss=loss, reused=reused)
                atomic_json(state_path, state)
                print(json.dumps(dict(event="progress", id=key, step=step, loss=loss, reused=reused)), flush=True)

            model, scales, fit = fit_cell(folder, config, train_valid, permutation, plan["signature"], device, progress)
            state["current"]["phase"] = "export_and_metrics"
            atomic_json(state_path, state)
            # TEST is opened only after a fit is complete and never passed to fit_cell.
            if "test" not in datasets[config["subject"]]:
                datasets[config["subject"]].update(read_subject(config["subject"], ("test",)))
                for split in ("train", "valid"):
                    assert not np.intersect1d(datasets[config["subject"]][split]["trial_id"],
                                             datasets[config["subject"]]["test"]["trial_id"]).size
            metrics = export_and_measure(folder, config, model, scales, datasets[config["subject"]], permutation)
            atomic_json(folder / "METRICS.json", metrics)
            atomic_json(folder / "PROVENANCE.json", dict(plan_signature=plan["signature"], config=config,
                inputs={s: rows["provenance"] for s, rows in datasets[config["subject"]].items()},
                permutation=permutation_record, checkpoint_sha256=fit["checkpoint_sha256"],
                training_targets="TRAIN only; complete position/direction row moves together in joint shuffle",
                export_labels="original labels on all splits", new_plots=False))
            hashes = {p.name: sha256(p) for p in folder.iterdir() if p.is_file()}
            state["records"][key] = dict(status="complete", folder=str(folder), config=config,
                                         artifact_hashes=hashes, reused_fit=fit.get("new_optimizer_updates") == 0)
            state["completed"] += 1
            aggregate(state)
            atomic_json(state_path, state)
            print(json.dumps(dict(event="cell_complete", id=key, completed=state["completed"], total=planned)), flush=True)
            del model
            gc.collect(); torch.cuda.empty_cache()
        state.update(status="complete", completed=planned, current=None)
        atomic_json(state_path, state)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        atomic_json(state_path, state)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
