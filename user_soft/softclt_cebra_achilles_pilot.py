"""Run the Achilles pilot with a trial-safe CEBRA mixed behavioral positive."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from cebra.distributions.index import ConditionalIndex
import numpy as np
import torch
from torch.nn import functional as F

from . import diagnose_achilles_neural_behavior_target as diagnostic
from . import softclt_cebra_achilles_runner as previous
from . import softclt_cebra_batches as batches
from . import temperature_grid_achilles_runner as grid


OUTPUT = grid.ROOT / "results/new_loss/achilles_softclt_cebra"
KS = (8, 16, 32, 64)
CONDITIONS = ("time_only", "time_neural", "hybrid_real", "hybrid_shuffle")
UPDATES = 10000
MILESTONES = (500, 1000, 2000, 5000, 10000)


class TrialSafeMixedSampler:
    """CEBRA mixed time_delta and nearest index with explicit donor/RNG constraints."""

    def __init__(self, position, direction, temporal, device):
        self.position = position.reshape(-1, 1).to(device)
        self.direction = direction.reshape(-1).to(device)
        self.index = ConditionalIndex(self.direction, self.position)
        self.donors = (temporal[:, 1] >= 0).nonzero(as_tuple=True)[0]
        ends = temporal[self.donors, 1]
        if not len(ends) or int(torch.unique(self.direction, return_counts=True)[1].min()) < 2:
            raise ValueError("Expected valid time_delta donors and at least two samples per direction")
        self.time_difference = self.position[ends.to(device)] - self.position[self.donors.to(device)]

    def sample(self, anchors, generator):
        device = self.position.device
        reference = anchors.to(device)
        donor = torch.randint(len(self.donors), (len(anchors),), generator=generator).to(device)
        query = self.position[reference] + self.time_difference[donor]
        # These are the same distances and discrete match as ConditionalIndex.search.
        distance = self.index.distance_matrix(query)
        distance.masked_fill_(self.direction[:, None] != self.direction[reference][None, :], torch.inf)
        distance[reference, torch.arange(len(reference), device=device)] = torch.inf
        return distance.argmin(dim=0).cpu()


@dataclass(frozen=True)
class PilotTrain:
    windows: torch.Tensor
    keep: np.ndarray
    trial: torch.Tensor
    time: torch.Tensor
    temporal: torch.Tensor
    neighbors: torch.Tensor
    distances: torch.Tensor
    behavior: dict
    shuffled: np.ndarray
    provenance: dict


def prepare_train(device):
    train = grid.read_subject("achilles", ("train",))["train"]
    keep = np.flatnonzero(train["valid_mask"])
    if len(keep) != 6642:
        raise ValueError("Expected 6642 strict interior windows")
    windows = train["prepared"]["windows"][keep]
    trial = torch.from_numpy(train["trial_id"][keep])
    time = torch.from_numpy(train["time_id"][keep])
    temporal = batches.temporal_choices(trial, time)
    profiles = windows.numpy().mean(1)
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero neural profile")
    neighbors, cosine = diagnostic.cross_trial_neighbors(profiles / norms, trial.numpy())
    neighbors = torch.from_numpy(neighbors)
    if not torch.all(trial[:, None] != trial[neighbors]):
        raise ValueError("Neural neighbors must come from other trials")
    perm_path = grid.OUTPUT / "achilles/shared/position_direction_TRAIN_PERMUTATION.npz"
    with np.load(perm_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["recipient_source_id"], train["source_id"])
        shuffled = diagnostic.restrict_permutation(archive["permutation"], keep)
    behavior = {key: TrialSafeMixedSampler(torch.from_numpy(train["position"][indices]),
                                           torch.from_numpy(train["direction"][indices]), temporal, device)
                for key, indices in (("hybrid_real", keep), ("hybrid_shuffle", shuffled))}
    sources = [Path(__file__), Path(batches.__file__), Path(previous.__file__),
               Path(grid.trial_soft.__file__), Path(diagnostic.__file__)]
    return PilotTrain(windows, keep, trial, time, temporal, neighbors, torch.from_numpy(1 - cosine),
                      behavior, shuffled, dict(
                          train=train["provenance"], previous_shuffle=dict(path=str(perm_path),
                                                                          sha256=grid.sha256(perm_path)),
                          restricted_shuffle_hash=grid.config_hash(shuffled.tolist()),
                          strict_support_hash=previous.tensor_hash(torch.from_numpy(train["source_id"][keep])),
                          code={str(p.relative_to(grid.ROOT)): grid.sha256(p) for p in sources},
                      ))


def make_behavior_batch(anchors, positives, shared, behavior_positive, n_windows, Q):
    """Put behavior mass on an existing column when candidates coincide."""
    matching = positives == behavior_positive[:, None]
    new_candidate = ~matching.any(dim=1)
    Q = torch.cat((Q + 0.5 * matching, 0.5 * new_candidate[:, None]), dim=1)
    positives = torch.cat((positives, behavior_positive[:, None]), dim=1)
    flat = torch.cat((anchors, positives.flatten(), shared))
    unique, inverse = torch.unique(flat, sorted=True, return_inverse=True)
    a, p, n = inverse.split((len(anchors), positives.numel(), len(shared)))
    columns = torch.full((n_windows,), len(shared), dtype=torch.long)
    columns[shared] = torch.arange(len(shared))
    keep = torch.ones((len(anchors), len(shared) + 1), dtype=torch.bool)
    keep.scatter_(1, columns[torch.cat((anchors[:, None], positives), dim=1)], False)
    batch = batches.HybridBatch(anchors, positives, shared, keep[:, :-1].contiguous(), unique,
                                a, p.reshape_as(positives), n)
    return batch, Q, new_candidate


def hybrid_loss(z, batch, Q, new_candidate, tau):
    z = F.normalize(z, dim=-1)
    ref = z[batch.anchor_offsets.to(z.device)]
    pos = z[batch.positive_offsets.to(z.device)]
    neg = z[batch.negative_offsets.to(z.device)]
    positive_logits = torch.einsum("bd,bkd->bk", ref, pos) / tau
    last = positive_logits[:, -1:].masked_fill(~new_candidate[:, None].to(z.device), -torch.inf)
    negative_logits = (ref @ neg.T / tau).masked_fill(~batch.negative_mask.to(z.device), -torch.inf)
    log_P = F.log_softmax(torch.cat((positive_logits[:, :-1], last, negative_logits), dim=1), dim=1)
    Q = F.pad(Q.to(z.device), (0, len(batch.negatives)))
    loss = -(Q * log_P.masked_fill(Q == 0, 0)).sum(1).mean()
    return batches.HybridSoftResult(loss, Q, log_P.exp())


def configuration(k, condition, updates=UPDATES):
    config = previous.configuration("time_neural", updates=updates)
    config.pop("beta")
    weights = {"time_only": [1.0, 0.0, 0.0], "time_neural": [0.25, 0.75, 0.0]}
    target_weights = weights.get(condition, [0.25, 0.25, 0.50])
    config.update(case=condition, k=0 if condition == "time_only" else k, requested_k=k,
                  rho=target_weights[0], behavior=condition.removeprefix("hybrid_") if
                  condition.startswith("hybrid_") else "none", target_weights=target_weights,
                  behavior_sampler="mixed time_delta: strict within-trial donors at +10; same direction; nearest position; exclude self",
                  behavior_rng_seed=grid.SEED + 10000)
    return config


def fit(folder, train, config, device, *, stop_after=None):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "RUNNING.lock"
    lock.touch(exist_ok=False)
    try:
        return _fit(folder, train, config, device, stop_after)
    finally:
        lock.unlink()


def _fit(folder, train, config, device, stop_after):
    checkpoint = folder / "checkpoint.pt"
    signature = grid.config_hash(dict(config=config, provenance=train.provenance,
                                      torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device)))
    torch.manual_seed(config["seed"])
    reference_rng = torch.Generator().manual_seed(config["seed"])
    behavior_rng = torch.Generator().manual_seed(config["behavior_rng_seed"])
    model = grid.trial_soft.make_model("cnn", train.windows.shape[-1], 3, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], betas=tuple(config["betas"]),
                                 eps=config["eps"], weight_decay=config["weight_decay"])
    history, elapsed, previous_peak = [], 0., 0
    initial_hash = grid.rat_runner.parameter_hash(model)
    if checkpoint.exists():
        saved = previous.checkpoint_at(checkpoint)
        if saved["signature"] != signature or saved["step"] != len(saved["history"]):
            raise RuntimeError("Pilot checkpoint does not match inputs and settings")
        history, elapsed, previous_peak = saved["history"], saved["training_seconds"], saved["peak_allocated_bytes"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        reference_rng.set_state(saved["reference_rng"])
        behavior_rng.set_state(saved["behavior_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        initial_hash = saved["initial_parameter_sha256"]
        del saved
    start_hash = grid.rat_runner.parameter_hash(model)
    stop = config["max_updates"] if stop_after is None else stop_after
    if not 1 <= stop <= config["max_updates"] or len(history) > stop:
        raise ValueError("Stop step outside the configured resume range")
    resumed_from = len(history)

    grid.atomic_json(folder / "config.json", config)
    condition = config["case"]
    k = config["k"]
    behavior_sampler = train.behavior.get(condition)
    if k:
        Q = batches.positive_target(train.distances[:, :k], None, beta=0,
                                    neural_temperature=config["neural_temperature"], rho=config["rho"])
    else:
        Q = torch.ones((len(train.windows), 1), dtype=train.windows.dtype)
    if behavior_sampler is not None:
        Q[:, 1:] /= 3
    candidates = train.neighbors[:, :k]
    windows = train.windows.to(device)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(len(history) + 1, stop + 1):
        started = perf_counter()
        anchors, positives = batches.draw_anchors_and_positives(train.temporal, candidates,
                                                               reference_rng, config["batch_size"])
        negatives = torch.randperm(len(windows), generator=reference_rng)[:config["negative_count"]]
        Q_step = Q[anchors]
        outside, collisions = 0, 0
        if behavior_sampler is None:
            batch = batches.compose_shared_batch(anchors, positives, negatives, len(windows))
        else:
            behavior_positive = behavior_sampler.sample(anchors, behavior_rng)
            batch, Q_step, new_candidate = make_behavior_batch(anchors, positives, negatives, behavior_positive,
                                                                 len(windows), Q_step)
            outside = int((positives[:, 1:] != behavior_positive[:, None]).all(dim=1).sum())
            collisions = int((~new_candidate).sum())
            if step == 1 and ((behavior_positive == anchors).any() or not torch.allclose(
                Q_step.sum(dim=1), torch.ones(len(anchors))
            )):
                raise RuntimeError("Behavioral positive IDs or target mass are invalid")
        optimizer.zero_grad(set_to_none=True)
        z = grid.trial_soft._encode(model, windows[batch.encode_indices.to(device)])
        if behavior_sampler is None:
            result = batches.evaluate_hybrid_soft(z, batch, Q_step, config["embedding_temperature"])
        else:
            result = hybrid_loss(z, batch, Q_step, new_candidate, config["embedding_temperature"])
        result.loss.backward()
        if not torch.isfinite(result.loss) or any(
            p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad
        ):
            raise FloatingPointError("Nonfinite or missing loss gradient")
        optimizer.step()
        entropy = -torch.special.xlogy(result.Q, result.Q).sum(1).mean()
        loss, H_Q = torch.stack((result.loss.detach(), entropy)).tolist()
        overlap = previous.negative_overlap(batch, train.trial, train.time, 10)
        elapsed += perf_counter() - started
        history.append(dict(
            update=step, train_loss=loss, cross_entropy=loss, Q_entropy=H_Q, KL_Q_P=loss - H_Q,
            training_seconds=elapsed, unique_encoded_windows=len(batch.encode_indices),
            behavior_outside_neural_k=outside, behavior_positive_collisions=collisions,
            reference_batch_sha256=previous.tensor_hash(anchors, positives[:, 0], negatives), **overlap,
        ))
        if step % config["checkpoint_interval"] == 0 or step == stop:
            peak = max(previous_peak, torch.cuda.max_memory_allocated(device))
            if step in MILESTONES or step == config["max_updates"]:
                previous.save_checkpoint(folder / f"model_{step:04d}.pt",
                                         dict(model=model.state_dict(), step=step, training_seconds=elapsed))
            previous.save_checkpoint(checkpoint, dict(
                signature=signature, step=step, history=history, training_seconds=elapsed,
                peak_allocated_bytes=peak, model=model.state_dict(), optimizer=optimizer.state_dict(),
                reference_rng=reference_rng.get_state(), behavior_rng=behavior_rng.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device),
                initial_parameter_sha256=initial_hash,
            ))
            grid.write_csv(folder / "training_history.csv", history)
            print(f"k={k} {condition} {step}/{config['max_updates']} CE={loss:.5f} train={elapsed:.1f}s", flush=True)
    end_hash = grid.rat_runner.parameter_hash(model)
    record = dict(
        status="complete" if len(history) == config["max_updates"] else "partial",
        updates=len(history), resumed_from=resumed_from, signature=signature, config=config, train=train.provenance,
        checkpoint_sha256=grid.sha256(checkpoint), training_seconds=elapsed,
        peak_allocated_bytes=max(previous_peak, torch.cuda.max_memory_allocated(device)),
        initial_parameter_sha256=initial_hash, start_parameter_sha256=start_hash, parameter_sha256=end_hash,
        parameters_changed=end_hash != start_hash,
        gpu=torch.cuda.get_device_name(device), python=sys.executable,
    )
    grid.atomic_json(folder / "FIT_MANIFEST.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", required=True)
    parser.add_argument("--k", type=int, choices=KS, default=32)
    args = parser.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if Path(sys.executable).resolve() != Path("C:/Users/loren/miniconda3/envs/cebra/python.exe").resolve():
        raise RuntimeError("Use the cebra environment")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    train = prepare_train(device)
    configs = [configuration(args.k, case) for case in CONDITIONS]
    output = OUTPUT / f"k_{args.k:02d}"
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(configurations=configs, inputs=train.provenance)
    plan_path = output / "PLAN.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("Pilot plan has changed")
    grid.atomic_json(plan_path, plan)
    for i, config in enumerate(configs):
        folder = output / config["case"]
        grid.atomic_json(output / "STATE.json", dict(completed=i, total=len(configs), current=str(folder)))
        fit(folder, train, config, device)
    grid.atomic_json(output / "STATE.json", dict(completed=len(configs), total=len(configs), current=None))


if __name__ == "__main__":
    main()
