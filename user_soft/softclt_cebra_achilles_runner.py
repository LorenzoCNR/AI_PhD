"""Fit the trial-safe Achilles hybrid with a shared TRAIN reference pool."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
import torch

from . import diagnose_achilles_neural_behavior_target as diagnostic
from . import softclt_cebra_batches as batches
from . import temperature_grid_achilles_runner as grid


OUTPUT = grid.OUTPUT.parent / "softclt_cebra" / "achilles"
CASE_SETTINGS = {
    "time_only": (1.0, 0.0, "none", 0),
    "time_neural": (0.5, 0.0, "none", 32),
    "hybrid_real_beta_0p5": (0.5, 0.5, "real", 32),
    "hybrid_shuffle_beta_0p5": (0.5, 0.5, "shuffle", 32),
    "hybrid_real_beta_1": (0.5, 1.0, "real", 32),
    "hybrid_shuffle_beta_1": (0.5, 1.0, "shuffle", 32),
}


@dataclass(frozen=True)
class TrainingData:
    windows: torch.Tensor
    trial_ids: torch.Tensor
    time_ids: torch.Tensor
    temporal: torch.Tensor
    neighbors: torch.Tensor
    targets: dict
    provenance: dict
    label_permutation: dict | None = None


def configuration(case, updates=grid.UPDATES):
    rho, beta, behavior, k = CASE_SETTINGS[case]
    return dict(
        case=case, subject="achilles", fold=0, seed=grid.SEED, architecture="cnn",
        model_architecture="offset10-model", output_dimension=3, hidden_units=32,
        k=k, rho=rho, beta=beta, behavior=behavior, neural_temperature=0.1,
        embedding_temperature=0.5, temporal_offset_bins=10, time_bin_ms=25,
        supports="strict_trial_interior", window_offsets=list(range(-5, 5)),
        batch_size=512, negative_count=512, anchors="uniform_with_replacement",
        reference_pool="uniform_shared_without_replacement_from_strict_train",
        negative_mask="self_and_selected_positives_only",
        optimizer="Adam", learning_rate=3e-4, betas=[0.9, 0.999], eps=1e-8,
        weight_decay=0.0, max_updates=updates, checkpoint_interval=500, deterministic_cuda=True,
    )


def tensor_hash(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(repr((tuple(value.shape), str(value.dtype))).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def read_training_data(cases):
    train = grid.read_subject("achilles", ("train",))["train"]
    keep = np.flatnonzero(train["valid_mask"])
    if len(keep) != 6642:
        raise ValueError("Expected 6642 strict TRAIN windows")
    windows = train["prepared"]["windows"][keep]
    trial_ids = torch.from_numpy(train["trial_id"][keep])
    time_ids = torch.from_numpy(train["time_id"][keep])
    temporal = batches.temporal_choices(trial_ids, time_ids, offset=10)
    targets = {}
    if "time_only" in cases:
        targets["time_only"] = torch.ones((len(keep), 1), dtype=windows.dtype)
    label_permutation = None
    neighbors = torch.empty((len(keep), 0), dtype=torch.long)
    if any(CASE_SETTINGS[case][3] for case in cases):
        profiles = windows.numpy().mean(axis=1)
        norms = np.linalg.norm(profiles, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("Cosine requires nonzero neural profiles")
        profiles /= norms
        nearest, cosine = diagnostic.cross_trial_neighbors(profiles, trial_ids.numpy())
        neighbors = torch.from_numpy(nearest[:, :32].copy())
        if not torch.all(trial_ids[neighbors] != trial_ids[:, None]):
            raise ValueError("Expected all neural candidates from other trials")
        D_N = torch.from_numpy(1 - cosine[:, :32])
        if any(CASE_SETTINGS[case][2] == "shuffle" for case in cases):
            perm_path = grid.OUTPUT / "achilles/shared/position_direction_TRAIN_PERMUTATION.npz"
            with np.load(perm_path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["recipient_source_id"], train["source_id"])
                donors = diagnostic.restrict_permutation(archive["permutation"], keep)
            label_permutation = dict(path=str(perm_path), sha256=grid.sha256(perm_path),
                                     mapping_hash=grid.config_hash(donors.tolist()))
        behavior_distances = {"none": None}
        for case in cases:
            rho, beta, behavior, k = CASE_SETTINGS[case]
            if k == 0:
                continue
            if behavior not in behavior_distances:
                indices = donors if behavior == "shuffle" else keep
                position = torch.from_numpy(train["position"][indices].ravel())
                direction = torch.from_numpy(train["direction"][indices])
                position_gap = (position[:, None] - position[neighbors]).abs()
                direction_gap = direction[:, None] != direction[neighbors]
                behavior_distances[behavior] = 0.5 * (position_gap / float(np.ptp(train["position"])) + direction_gap)
            targets[case] = batches.positive_target(D_N, behavior_distances[behavior], beta, rho=rho)
    sources = (Path(__file__), Path(batches.__file__), Path(diagnostic.__file__),
               Path(grid.__file__), Path(grid.trial_soft.__file__), Path(grid.rat_runner.__file__))
    provenance = dict(
        train_input=train["provenance"], windows=len(keep), trials=len(torch.unique(trial_ids)),
        source_ids_sha256=tensor_hash(torch.from_numpy(train["source_id"][keep])),
        temporal_choices_sha256=tensor_hash(temporal),
        code_hashes={str(path.relative_to(grid.ROOT)): grid.sha256(path) for path in sources},
    )
    return TrainingData(windows, trial_ids, time_ids, temporal, neighbors, targets, provenance, label_permutation)


def negative_overlap(batch, trial_ids, time_ids, window_bins):
    """Count valid anchor–negative pairs that share any of their input bins."""
    same_trial = trial_ids[batch.anchors, None] == trial_ids[batch.negatives]
    close_in_time = (time_ids[batch.anchors, None] - time_ids[batch.negatives]).abs() < window_bins
    overlap = batch.negative_mask & same_trial & close_in_time
    pairs = int(overlap.sum())
    valid = int(batch.negative_mask.sum())
    return dict(overlapping_negative_pairs=pairs, valid_negative_pairs=valid,
                anchors_with_overlapping_negative=int(overlap.any(dim=1).sum()),
                distinct_overlapping_pool_windows=int(overlap.any(dim=0).sum()),
                overlapping_fraction=pairs / valid if valid else 0.0)


def checkpoint_at(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def fit_case(folder, train, config, device, *, stop_after=None):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "RUNNING.lock"
    lock.touch(exist_ok=False)
    try:
        return _fit_case(folder, train, config, torch.device(device), stop_after)
    finally:
        lock.unlink()


def _fit_case(folder, train, config, device, stop_after):
    case = config["case"]
    target = train.targets[case]
    neighbors = train.neighbors[:, :config["k"]]
    if neighbors.shape[1] != config["k"] or target.shape != (len(train.windows), 1 + config["k"]):
        raise ValueError("Target and neural candidate counts do not match the configuration")
    max_updates = config["max_updates"]
    stop = max_updates if stop_after is None else stop_after
    if not 1 <= stop <= max_updates:
        raise ValueError("Stop step must be in the configured update range")
    provenance = dict(
        **train.provenance, targets_sha256=tensor_hash(target), neighbors_sha256=tensor_hash(neighbors),
        label_permutation=train.label_permutation if config["behavior"] == "shuffle" else None,
        torch_version=str(torch.__version__), device_type=device.type,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG") if device.type == "cuda" else None,
    )
    signature = grid.config_hash(dict(config=config, provenance=provenance))
    checkpoint = folder / "checkpoint.pt"
    saved = checkpoint_at(checkpoint) if checkpoint.exists() else None
    if saved is not None and saved["signature"] != signature:
        raise RuntimeError("Checkpoint settings or input hashes differ from this run")

    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = grid.trial_soft.make_model(config["architecture"], train.windows.shape[-1],
                                      config["output_dimension"], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                  betas=tuple(config["betas"]), eps=config["eps"],
                                  weight_decay=config["weight_decay"])
    history, step = [], 0
    initial_hash = grid.rat_runner.parameter_hash(model)
    if saved is not None:
        step, history = saved["step"], saved["history"]
        if step != len(history) or step > stop or (step and history[-1]["update"] != step):
            raise RuntimeError("Checkpoint history does not match the requested update range")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        initial_hash = saved["initial_parameter_sha256"]
        generator.set_state(saved["sampler_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    start_hash = grid.rat_runner.parameter_hash(model)
    if saved is not None and start_hash != saved["parameter_sha256"]:
        raise RuntimeError("Restored parameters do not match the checkpoint")
    resumed_from = step
    del saved
    grid.atomic_json(folder / "config.json", config)
    grid.atomic_json(folder / "PROVENANCE.json", provenance)
    windows = train.windows.to(device)
    target = target.to(device)
    model.train()
    while step < stop:
        batch = batches.draw_shared_batch(train.temporal, neighbors, generator,
                                           batch_size=config["batch_size"],
                                           negative_count=config["negative_count"])
        optimizer.zero_grad(set_to_none=True)
        z = grid.trial_soft._encode(model, windows[batch.encode_indices.to(device)])
        result = batches.evaluate_hybrid_soft(z, batch, target[batch.anchors.to(device)],
                                              temperature=config["embedding_temperature"])
        if not torch.isfinite(result.loss):
            raise FloatingPointError("Nonfinite training loss")
        result.loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
            raise FloatingPointError("Missing or nonfinite training gradient")
        optimizer.step()
        step += 1
        with torch.no_grad():
            entropy = -torch.special.xlogy(result.Q, result.Q).sum(dim=1).mean()
            loss = float(result.loss)
            Q_entropy = float(entropy)
        history.append(dict(
            update=step, train_loss=loss, cross_entropy=loss, Q_entropy=Q_entropy, KL_Q_P=loss-Q_entropy,
            reference_batch_sha256=tensor_hash(batch.anchors, batch.positives[:, 0], batch.negatives),
            candidate_batch_sha256=tensor_hash(batch.anchors, batch.positives, batch.negatives),
            unique_encoded_windows=len(batch.encode_indices), positive_columns=batch.positives.shape[1],
            **negative_overlap(batch, train.trial_ids, train.time_ids, len(config["window_offsets"])),
        ))
        if step % config["checkpoint_interval"] == 0 or step == stop:
            save_checkpoint(checkpoint, dict(
                signature=signature, config=config, step=step, history=history,
                model=model.state_dict(), optimizer=optimizer.state_dict(), sampler_rng=generator.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                initial_parameter_sha256=initial_hash, parameter_sha256=grid.rat_runner.parameter_hash(model),
            ))
            grid.write_csv(folder / "training_history.csv", history)
            print(f"{case} {step}/{max_updates} CE={loss:.6f} H(Q)={Q_entropy:.6f}", flush=True)

    end_hash = grid.rat_runner.parameter_hash(model)
    grid.write_csv(folder / "training_history.csv", history)
    record = dict(
        status="complete" if step == max_updates else "partial", case=case, signature=signature,
        updates=step, resumed_from=resumed_from, new_optimizer_updates=step-resumed_from,
        checkpoint_sha256=grid.sha256(checkpoint), initial_parameter_sha256=initial_hash,
        start_parameter_sha256=start_hash, parameter_sha256=end_hash,
        parameters_changed_this_run=end_hash != start_hash, last=history[-1],
    )
    grid.atomic_json(folder / "FIT_MANIFEST.json", record)
    return record


def smoke_test(train, device):
    base = OUTPUT / "smoke_runner"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run_", dir=base))
    full_plan = {case: configuration(case) for case in CASE_SETTINGS}
    grid.atomic_json(output / "CONFIGURAZIONE_FIT.json", full_plan)
    cases = {}
    reference_streams, hybrid_streams = [], []
    for case in CASE_SETTINGS:
        config = configuration(case, updates=3)
        folder = output / case
        first = fit_case(folder / "resumed", train, config, device, stop_after=2)
        resumed = fit_case(folder / "resumed", train, config, device)
        uninterrupted = fit_case(folder / "uninterrupted", train, config, device)
        if not all(run["parameters_changed_this_run"] for run in (first, resumed, uninterrupted)):
            raise RuntimeError(f"{case}: parameters did not change")
        if resumed["resumed_from"] != 2 or resumed["start_parameter_sha256"] != first["parameter_sha256"]:
            raise RuntimeError(f"{case}: checkpoint state was not restored")
        left = checkpoint_at(folder / "resumed/checkpoint.pt")
        right = checkpoint_at(folder / "uninterrupted/checkpoint.pt")
        for key in ("sampler_rng", "torch_rng", "cuda_rng"):
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
        for key in ("model", "optimizer"):
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
        max_parameter_difference = max(float((left["model"][name] - right["model"][name]).abs().max())
                                       for name in left["model"])
        for key in ("reference_batch_sha256", "candidate_batch_sha256", "overlapping_negative_pairs",
                    "valid_negative_pairs", "positive_columns"):
            if [row[key] for row in left["history"]] != [row[key] for row in right["history"]]:
                raise RuntimeError(f"{case}: {key} changed after checkpoint resume")
        if left["history"] != right["history"]:
            raise RuntimeError(f"{case}: the resumed history differs from the uninterrupted run")
        reference_streams.append([row["reference_batch_sha256"] for row in left["history"]])
        if case != "time_only":
            hybrid_streams.append([row["candidate_batch_sha256"] for row in left["history"]])
        pairs = sum(row["overlapping_negative_pairs"] for row in left["history"])
        valid = sum(row["valid_negative_pairs"] for row in left["history"])
        cases[case] = dict(
            resumed_from=resumed["resumed_from"], updates=resumed["updates"],
            parameters_changed_before_and_after_resume=True, sampler_replay_exact=True,
            resumed_parameters_bitwise_equal=resumed["parameter_sha256"] == uninterrupted["parameter_sha256"],
            max_abs_resumed_parameter_difference=max_parameter_difference,
            last=resumed["last"], overlapping_negative_pairs=pairs, valid_negative_pairs=valid,
            overlapping_fraction=pairs/valid, history=str(folder / "resumed/training_history.csv"),
        )
    if not all(seq == reference_streams[0] for seq in reference_streams):
        raise RuntimeError("Anchors, temporal positives or reference pool differ across cases")
    if not all(seq == hybrid_streams[0] for seq in hybrid_streams):
        raise RuntimeError("Hybrid cases do not share candidate IDs")
    summary = dict(
        status="passed", output=str(output), gpu=torch.cuda.get_device_name(device), cases=cases,
        smoke_updates=3 * 2 * len(cases), full_fits_started=0, shared_reference_stream_exact=True,
        shared_hybrid_candidate_stream_exact=True, configuration=str(output / "CONFIGURAZIONE_FIT.json"),
    )
    grid.atomic_json(output / "SMOKE_SUMMARY.json", summary)
    grid.atomic_json(base / "SMOKE_SUMMARY.json", summary)
    print(json.dumps(summary), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Exercise all cases for three updates with resume")
    mode.add_argument("--fit", choices=CASE_SETTINGS, help="Run or resume exactly one full case")
    args = parser.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    expected_env = Path("C:/Users/loren/miniconda3/envs/cebra/python.exe")
    if Path(sys.executable).resolve() != expected_env.resolve() or not torch.cuda.is_available():
        raise RuntimeError("Use the cebra environment with CUDA.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    if args.smoke:
        smoke_test(read_training_data(tuple(CASE_SETTINGS)), device)
    else:
        fit_case(OUTPUT / "fit_v1" / args.fit, read_training_data((args.fit,)),
                 configuration(args.fit), device)


if __name__ == "__main__":
    main()
