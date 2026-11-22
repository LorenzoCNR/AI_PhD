"""Run the joint behavior-only control with the mixed CEBRA sampler."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from . import softclt_cebra_achilles_pilot as pilot
from . import softclt_cebra_batches as batches


grid = pilot.grid
previous = pilot.previous
OUTPUT = pilot.OUTPUT / "behavior_only"
CONDITIONS = ("behavior_only_real", "behavior_only_shuffle")


def prepare(device):
    train = grid.read_subject("achilles", ("train",))["train"]
    keep = np.flatnonzero(train["valid_mask"])
    if len(keep) != 6642:
        raise ValueError("Expected the same 6642 strict training windows")
    trial = torch.from_numpy(train["trial_id"][keep])
    time = torch.from_numpy(train["time_id"][keep])
    temporal = batches.temporal_choices(trial, time)
    perm_path = grid.OUTPUT / "achilles/shared/position_direction_TRAIN_PERMUTATION.npz"
    with np.load(perm_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["recipient_source_id"], train["source_id"])
        shuffled = pilot.diagnostic.restrict_permutation(archive["permutation"], keep)
    provenance = dict(
        source=train["provenance"],
        strict_support_hash=previous.tensor_hash(torch.from_numpy(train["source_id"][keep])),
        restricted_shuffle_hash=grid.config_hash(shuffled.tolist()),
        permutation_sha256=grid.sha256(perm_path),
        runner_sha256=grid.sha256(Path(__file__)),
        behavior_sampler_sha256=grid.sha256(Path(pilot.__file__)),
    )
    samplers = {name: pilot.TrialSafeMixedSampler(torch.from_numpy(train["position"][indices]),
                                                 torch.from_numpy(train["direction"][indices]), temporal, device)
                for name, indices in zip(CONDITIONS, (keep, shuffled))}
    return train["prepared"]["windows"][keep], trial, time, temporal, samplers, provenance


def fit(folder, prepared, case, device, updates=pilot.UPDATES):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "RUNNING.lock"
    lock.touch(exist_ok=False)
    try:
        return _fit(folder, prepared, case, device, updates)
    finally:
        lock.unlink()


def _fit(folder, prepared, case, device, updates):
    windows, trial, time, temporal, samplers, provenance = prepared
    config = pilot.configuration(32, "hybrid_real", updates=updates)
    config.update(case=case, k=0, requested_k=None, rho=0.0, target_weights=[0., 0., 1.],
                  behavior="shuffle" if case.endswith("shuffle") else "real")
    checkpoint = folder / "checkpoint.pt"
    signature = grid.config_hash(dict(config=config, provenance=provenance, torch=str(torch.__version__),
                                      gpu=torch.cuda.get_device_name(device)))
    grid.atomic_json(folder / "config.json", config)
    torch.manual_seed(config["seed"])
    reference_rng = torch.Generator().manual_seed(config["seed"])
    behavior_rng = torch.Generator().manual_seed(config["behavior_rng_seed"])
    model = grid.trial_soft.make_model("cnn", windows.shape[-1], 3, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], betas=tuple(config["betas"]),
                                 eps=config["eps"], weight_decay=config["weight_decay"])
    history, elapsed, peak = [], 0., 0
    if checkpoint.exists():
        saved = previous.checkpoint_at(checkpoint)
        if saved["signature"] != signature or len(saved["history"]) != saved["step"]:
            raise RuntimeError("Checkpoint does not match this behavior-only run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        reference_rng.set_state(saved["reference_rng"])
        behavior_rng.set_state(saved["behavior_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        history, elapsed, peak = saved["history"], saved["training_seconds"], saved["peak_allocated_bytes"]
        del saved
    windows = windows.to(device)
    no_neighbors = torch.empty((len(windows), 0), dtype=torch.long)
    Q = torch.ones((config["batch_size"], 1), device=device)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(len(history)+1, updates+1):
        started = perf_counter()
        # Preserve the reference RNG stream. The temporal draw is used only in the audit hash.
        anchors, temporal_audit = batches.draw_anchors_and_positives(temporal, no_neighbors, reference_rng,
                                                                    config["batch_size"])
        shared = torch.randperm(len(windows), generator=reference_rng)[:config["negative_count"]]
        behavior = samplers[case].sample(anchors, behavior_rng)[:, None]
        batch = batches.compose_shared_batch(anchors, behavior, shared, len(windows))
        optimizer.zero_grad(set_to_none=True)
        z = grid.trial_soft._encode(model, windows[batch.encode_indices.to(device)])
        result = batches.evaluate_hybrid_soft(z, batch, Q, config["embedding_temperature"])
        result.loss.backward()
        if not torch.isfinite(result.loss) or any(
            p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad
        ):
            raise FloatingPointError("Nonfinite or missing training gradient")
        optimizer.step()
        loss = float(result.loss.detach())
        overlap = previous.negative_overlap(batch, trial, time, 10)
        elapsed += perf_counter() - started
        history.append(dict(update=step, train_loss=loss, cross_entropy=loss, Q_entropy=0., KL_Q_P=loss,
                            training_seconds=elapsed, unique_encoded_windows=len(batch.encode_indices),
                            reference_batch_sha256=previous.tensor_hash(anchors, temporal_audit[:, 0], shared),
                            **overlap))
        if step % config["checkpoint_interval"] == 0 or step == updates:
            peak = max(peak, torch.cuda.max_memory_allocated(device))
            if step in pilot.MILESTONES or step == updates:
                previous.save_checkpoint(folder / f"model_{step:04d}.pt",
                                         dict(model=model.state_dict(), step=step, training_seconds=elapsed))
            previous.save_checkpoint(checkpoint, dict(
                signature=signature, step=step, history=history, training_seconds=elapsed,
                peak_allocated_bytes=peak, model=model.state_dict(), optimizer=optimizer.state_dict(),
                reference_rng=reference_rng.get_state(), behavior_rng=behavior_rng.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device),
            ))
            grid.write_csv(folder / "training_history.csv", history)
            print(f"{case} {step}/{updates} CE={loss:.5f} train={elapsed:.1f}s", flush=True)
    record = dict(status="complete", updates=len(history), config=config, signature=signature,
                  checkpoint_sha256=grid.sha256(checkpoint), training_seconds=elapsed, peak_allocated_bytes=peak,
                  gpu=torch.cuda.get_device_name(device), train=provenance)
    grid.atomic_json(folder / "FIT_MANIFEST.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, action="store_true")
    parser.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if Path(sys.executable).resolve() != Path("C:/Users/loren/miniconda3/envs/cebra/python.exe").resolve():
        raise RuntimeError("Use the cebra environment")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    prepared = prepare(device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(CONDITIONS):
        grid.atomic_json(OUTPUT / "STATE.json", dict(completed=index, total=len(CONDITIONS), case=case))
        fit(OUTPUT / case, prepared, case, device)
    grid.atomic_json(OUTPUT / "STATE.json", dict(completed=len(CONDITIONS), total=len(CONDITIONS), case=None))


if __name__ == "__main__":
    main()
