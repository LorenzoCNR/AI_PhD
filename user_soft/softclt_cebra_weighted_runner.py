"""Opt-in runner for independent temporal, neural and behavioral masses."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

from . import softclt_cebra_achilles_pilot as pilot
from . import softclt_cebra_batches as batches
from . import softclt_cebra_target_shuffle as targets


grid, previous = pilot.grid, pilot.previous
OUTPUT = pilot.OUTPUT / "configured_weights"


def check_weights(weights):
    if len(weights) != 3 or not all(math.isfinite(w) and 0 <= w <= 1 for w in weights):
        raise ValueError("Expected three nonnegative finite masses")
    if not math.isclose(sum(weights), 1, abs_tol=1e-9, rel_tol=0):
        raise ValueError("Temporal, neural and behavioral masses must sum to one")


def base_positive_weights(distances, weights, neural_temperature=0.1):
    check_weights(weights)
    lambda_T, lambda_N, _ = weights
    rows = []
    if lambda_T > 0:
        rows.append(distances.new_full((len(distances), 1), lambda_T))
    if lambda_N > 0:
        if distances.shape[1] == 0:
            raise ValueError("A positive neural mass requires neural neighbors")
        rows.append(lambda_N * F.softmax(-distances / neural_temperature, dim=1))
    return torch.cat(rows, 1) if rows else distances[:, :0]


def weighted_batch(anchors, sequence, pool, behavior, base_Q, weights, n_windows):
    """A zero-mass branch contributes no standalone columns to P."""
    lambda_T, lambda_N, lambda_B = weights
    columns = sequence[:, int(lambda_T == 0):]
    if lambda_N == 0:
        columns = columns[:, :int(lambda_T > 0)]
    if columns.shape != base_Q.shape:
        raise ValueError("Active positive candidates and their masses do not match")
    if lambda_B == 0:
        return batches.compose_shared_batch(anchors, columns, pool, n_windows), base_Q, None
    if behavior is None or (behavior == anchors).any():
        raise ValueError("Expected one non-self behavioral positive per anchor")
    if columns.shape[1] == 0:
        batch = batches.compose_shared_batch(anchors, behavior[:, None], pool, n_windows)
        return batch, torch.ones((len(anchors), 1), dtype=base_Q.dtype), None
    batch, behavior_Q, separate = pilot.make_behavior_batch(
        anchors, columns, pool, behavior, n_windows, torch.zeros_like(base_Q)
    )
    # The existing collision helper gives the active behavioral column a mass of one half.
    Q = F.pad(base_Q, (0, 1)) + (2 * lambda_B) * behavior_Q
    return batch, Q, separate


def fit_configured(folder, train, config, device):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "RUNNING.lock"
    lock.touch(exist_ok=False)
    try:
        return _fit(folder, train, config, device)
    finally:
        lock.unlink()


def _fit(folder, train, config, device):
    weights = config["target_weights"]
    check_weights(weights)
    checkpoint = folder / "checkpoint.pt"
    code = grid.sha256(Path(__file__))
    signature = grid.config_hash(dict(config=config, input=train.provenance, code=code,
                                      torch=str(torch.__version__), device=torch.cuda.get_device_name(device)))
    torch.manual_seed(config["seed"])
    reference_rng = torch.Generator().manual_seed(config["seed"])
    behavior_rng = torch.Generator().manual_seed(config["behavior_rng_seed"])
    model = grid.trial_soft.make_model("cnn", train.windows.shape[-1], 3, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], betas=tuple(config["betas"]),
                                 eps=config["eps"], weight_decay=config["weight_decay"])
    history, elapsed, peak = [], 0., 0
    if checkpoint.exists():
        saved = previous.checkpoint_at(checkpoint)
        if saved["signature"] != signature or len(saved["history"]) != saved["step"]:
            raise RuntimeError("Configuration or checkpoint has changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        reference_rng.set_state(saved["reference_rng"])
        behavior_rng.set_state(saved["behavior_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        history, elapsed, peak = saved["history"], saved["training_seconds"], saved["peak_allocated_bytes"]
        del saved
    grid.atomic_json(folder / "config.json", config)
    grid.atomic_json(folder / "PROVENANCE.json", dict(train=train.provenance, runner_sha256=code))
    k = config["requested_k"] if weights[1] else 0
    base_Q = base_positive_weights(train.distances[:, :k], weights, config["neural_temperature"])
    behavior_sampler = train.behavior[config["case"]] if weights[2] else None
    windows = train.windows.to(device)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    end = config["max_updates"]
    for step in range(len(history) + 1, end + 1):
        started = perf_counter()
        anchors, sequence = batches.draw_anchors_and_positives(train.temporal, train.neighbors[:, :k],
                                                              reference_rng, config["batch_size"])
        pool = torch.randperm(len(windows), generator=reference_rng)[:config["negative_count"]]
        behavior = behavior_sampler.sample(anchors, behavior_rng) if behavior_sampler else None
        batch, Q, separate = weighted_batch(anchors, sequence, pool, behavior, base_Q[anchors], weights, len(windows))
        optimizer.zero_grad(set_to_none=True)
        z = grid.trial_soft._encode(model, windows[batch.encode_indices.to(device)])
        tau = config["embedding_temperature"]
        result = (batches.evaluate_hybrid_soft(z, batch, Q, tau) if separate is None
                  else pilot.hybrid_loss(z, batch, Q, separate, tau))
        if step == 1 and not torch.allclose(Q.sum(1), torch.ones(len(anchors))):
            raise ValueError("Invalid target normalization")
        result.loss.backward()
        if not torch.isfinite(result.loss) or any(
            p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad
        ):
            raise FloatingPointError("Missing or nonfinite training gradient")
        optimizer.step()
        loss, entropy = torch.stack((result.loss.detach(), -torch.special.xlogy(result.Q, result.Q).sum(1).mean())).tolist()
        overlap = previous.negative_overlap(batch, train.trial, train.time, 10)
        elapsed += perf_counter() - started
        history.append(dict(update=step, train_loss=loss, cross_entropy=loss, Q_entropy=entropy,
                            KL_Q_P=loss-entropy, training_seconds=elapsed, unique_encoded_windows=len(batch.encode_indices),
                            reference_batch_sha256=previous.tensor_hash(anchors, sequence[:, 0], pool), **overlap))
        if step % config["checkpoint_interval"] == 0 or step == end:
            peak = max(peak, torch.cuda.max_memory_allocated(device))
            if step in pilot.MILESTONES or step == end:
                previous.save_checkpoint(folder / f"model_{step:04d}.pt",
                                         dict(model=model.state_dict(), step=step, training_seconds=elapsed))
            previous.save_checkpoint(checkpoint, dict(
                signature=signature, step=step, history=history, training_seconds=elapsed, peak_allocated_bytes=peak,
                model=model.state_dict(), optimizer=optimizer.state_dict(), reference_rng=reference_rng.get_state(),
                behavior_rng=behavior_rng.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device),
            ))
            grid.write_csv(folder / "training_history.csv", history)
            print(f"{step}/{end} CE={loss:.5f}", flush=True)
    grid.atomic_json(folder / "FIT_MANIFEST.json", dict(
        status="complete", updates=len(history), config=config, signature=signature,
        training_seconds=elapsed, peak_allocated_bytes=peak, checkpoint_sha256=grid.sha256(checkpoint),
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True, action="store_true")
    parser.add_argument("--lambda-t", type=float, required=True)
    parser.add_argument("--lambda-n", type=float, required=True)
    parser.add_argument("--lambda-b", type=float, required=True)
    parser.add_argument("--target", choices=(*targets.TARGETS, "position_direction"), default="position_direction")
    parser.add_argument("--labels", choices=("real", "shuffle"), default="real")
    parser.add_argument("--k", type=int, choices=pilot.KS, default=32)
    parser.add_argument("--updates", type=int, default=pilot.UPDATES)
    args = parser.parse_args(argv)
    weights = [args.lambda_t, args.lambda_n, args.lambda_b]
    check_weights(weights)
    if args.updates < 1:
        raise ValueError("Updates must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if Path(sys.executable).resolve() != Path("C:/Users/loren/miniconda3/envs/cebra/python.exe").resolve():
        raise RuntimeError("Use the cebra environment")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    train = pilot.prepare_train(device)
    if args.target in targets.TARGETS and args.lambda_b:
        source = grid.read_subject("achilles", ("train",))["train"]
        train = targets.prepare_target(train, source, args.target, device)
    case = f"hybrid_{args.labels}" if args.lambda_b else "time_neural"
    config = pilot.configuration(args.k, case, args.updates)
    if args.target in targets.TARGETS and args.lambda_b:
        config["behavior_sampler"] = targets.configuration(args.target, case)["behavior_sampler"]
    config.update(target_weights=weights, rho=args.lambda_t, k=args.k if args.lambda_n else 0,
                  active_behavior=args.target if args.lambda_b else None)
    fit_configured(OUTPUT / grid.config_hash(config)[:14], train, config, device)


if __name__ == "__main__":
    main()
