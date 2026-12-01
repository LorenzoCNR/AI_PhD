"""Matched active-monkey Soft-Time Transformer runs with 20/40 ms contexts.

This follows the sampled 100 ms pilot on CPU or CUDA. It preserves
the pilot's TRAIN/VALID/TEST split, anchor/positive/negative RNG streams,
initial model parameters, objective, and decoder protocol.  Only the input
context width changes from 10 bins to 20 or 40 bins.  No trial boundary is
crossed: context centers are clamped to valid centers within their own trial.

No fit is run unless ``--execute`` is supplied explicitly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from user_soft import monkey_data, rat_runner, recovered_encoders, transformer_runner
from user_soft.data import assert_disjoint
from user_soft.loss import evaluate_soft
from user_soft.rat_runner import atomic_json

from . import run_monkey_time_sampling_pilot as pilot
from . import run_monkey_time_lag_100ms as lag100_runner
from . import run_time_soft, soft_trial_safe
from .cebra_trial_safe import trial_bounds
from .prepare_data import PROJECT, sha256
from .score_monkey_time_sampling_pilot import fit_decoders, metrics, predictions


SEED = 42
STEPS = 10_000
BATCH_SIZE = 512
TIME_OFFSET = 100
TIME_SIGMA = 2.0
TEMPERATURE = 1.0
LEARNING_RATE = 3e-4
CONTEXT_BINS = (20, 40)
SUPPORTED_CONTEXT_BINS = (10, *CONTEXT_BINS)
CHECKPOINTS = (500, 2_000, 5_000, STEPS)
DEVICE = torch.device("cpu")

OUTPUT = (PROJECT / "results/figura_3/b/stime/"
          "transformer_context_20_40_lag100_cpu")
BASELINE = lag100_runner.OUTPUT / "sampled"
BASELINE_MANIFEST = BASELINE / "manifest.json"
BASELINE_FINAL = BASELINE / f"step_{STEPS:05d}.pt"
BASELINE_RESULTS = lag100_runner.OUTPUT / "results.json"
BASELINE_COMPARISON = lag100_runner.OUTPUT / "heldout_comparison.csv"
BASELINE_PREDICTIONS = lag100_runner.OUTPUT / "heldout_predictions_100ms.npz"


def _sha_bytes(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _model_hash(model: nn.Module) -> str:
    return soft_trial_safe._data_hash(model.state_dict(), {})


class VariableContextTransformer(nn.Module):
    """Same Transformer module/state-dict as the 10-bin pilot adapter."""

    def __init__(self, n_features: int, config: dict, context_bins: int):
        super().__init__()
        self.context_bins = int(context_bins)
        self.encoder = recovered_encoders.TemporalTransformerEncoder(
            n_features=n_features,
            embedding_dim=config["output_dimension"],
            **config["transformer_settings"],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # _encode supplies the existing CNN-style adapter layout [B,F,T].
        if x.ndim != 3 or x.shape[-1] != self.context_bins:
            raise ValueError(
                f"Expected [batch, features, {self.context_bins}] input; got {tuple(x.shape)}"
            )
        return self.encoder(x.transpose(1, 2))


def _model_config() -> dict:
    config = transformer_runner.frozen_config(
        "trial_safe", 0, SEED, "soft_v1_stable"
    )
    config["output_dimension"] = 4
    return config


def make_model(context_bins: int) -> nn.Module:
    """Build the original 4D model with a context-length-neutral adapter."""
    if context_bins not in SUPPORTED_CONTEXT_BINS:
        raise ValueError(f"context_bins must be one of {SUPPORTED_CONTEXT_BINS}")
    config = _model_config()
    model = VariableContextTransformer(65, config, context_bins)
    return model.to(DEVICE)


def data_for(rows) -> dict[str, torch.Tensor]:
    neural = np.asarray(rows.neural, dtype=np.float32)
    time_id = np.asarray(rows.time_id, dtype=np.int64)
    trial_id = np.asarray(rows.trial_id, dtype=np.int64)
    source_id = np.asarray(rows.source_id, dtype=np.int64)
    if neural.ndim != 2 or neural.shape[1] != 65 or not np.isfinite(neural).all():
        raise ValueError(f"Unexpected monkey neural array: {neural.shape}")
    if any(a.shape != (len(neural),) for a in (time_id, trial_id, source_id)):
        raise ValueError("Time/trial/source identifiers do not align with neural rows")
    starts, ends = trial_bounds(trial_id, len(neural))
    return {
        "neural": torch.from_numpy(neural),
        "time_id": torch.from_numpy(time_id),
        "trial_id": torch.from_numpy(trial_id),
        "source_id": torch.from_numpy(source_id),
        "trial_start": torch.as_tensor(starts, dtype=torch.long),
        "trial_end": torch.as_tensor(ends, dtype=torch.long),
    }


def context_offsets(context_bins: int) -> torch.Tensor:
    if context_bins not in SUPPORTED_CONTEXT_BINS:
        raise ValueError(f"context_bins must be one of {SUPPORTED_CONTEXT_BINS}")
    left = context_bins // 2
    right = context_bins - left
    return torch.arange(-left, right, dtype=torch.long)


def context_windows(data: dict[str, torch.Tensor], centers, context_bins: int) -> torch.Tensor:
    """Gather centered, trial-safe contexts using the original edge clamp rule."""
    centers = torch.as_tensor(centers, dtype=torch.long).reshape(-1)
    if not len(centers):
        return torch.empty((0, context_bins, data["neural"].shape[1]), dtype=torch.float32)
    if torch.any(centers < 0) or torch.any(centers >= len(data["neural"])):
        raise IndexError("context center outside split")
    offsets = context_offsets(context_bins)
    left = context_bins // 2
    right = context_bins - left
    lo = data["trial_start"][centers] + left
    hi = data["trial_end"][centers] - (right - 1)
    if torch.any(hi < lo):
        raise ValueError(f"A trial is shorter than the {context_bins}-bin context")
    clamped_centers = torch.maximum(torch.minimum(centers, hi), lo)
    support = clamped_centers[:, None] + offsets[None, :]
    if not torch.equal(
        data["trial_id"][support],
        data["trial_id"][centers, None].expand_as(support),
    ):
        raise ValueError("A neural context crossed a trial boundary")
    expected_time = data["time_id"][clamped_centers, None] + offsets[None, :]
    if not torch.equal(data["time_id"][support], expected_time):
        raise ValueError("Context timestamps are not consecutive inside the trial")
    return data["neural"][support]


def encode(model: nn.Module, data: dict[str, torch.Tensor], centers,
           context_bins: int, *, batch_size: int = BATCH_SIZE) -> torch.Tensor:
    centers = torch.as_tensor(centers, dtype=torch.long).reshape(-1)
    chunks = []
    model.eval()
    with torch.inference_mode():
        for chunk in centers.split(batch_size):
            windows = context_windows(data, chunk, context_bins).to(DEVICE)
            z = soft_trial_safe._encode(model, windows)
            chunks.append(F.normalize(z, dim=1).cpu())
    if not chunks:
        return torch.empty((0, 4), dtype=torch.float32)
    return torch.cat(chunks)


def sampled_loss(model: nn.Module, data: dict[str, torch.Tensor], candidates: torch.Tensor,
                 anchors: torch.Tensor, positives: torch.Tensor, shared: torch.Tensor,
                 context_bins: int) -> tuple[torch.Tensor, int]:
    encoded, inverse = torch.unique(
        torch.cat((anchors, positives, shared)), return_inverse=True
    )
    a, p, s = inverse.to(DEVICE).split((len(anchors), len(positives), len(shared)))
    global_centers = candidates[encoded]
    windows = context_windows(data, global_centers, context_bins).to(DEVICE)
    z = F.normalize(soft_trial_safe._encode(model, windows), dim=1)
    positive_similarity = (z[a] * z[p]).sum(1)
    scores = (z[a] @ z[s].T).masked_fill(a[:, None] == s[None, :], -torch.inf)
    log_z = scores.logsumexp(1) + math.log(len(candidates) / len(shared))
    return (log_z - positive_similarity).mean(), len(encoded)


def sampled_update(model: nn.Module, data: dict[str, torch.Tensor], candidates: torch.Tensor,
                   anchors: torch.Tensor, rng: torch.Generator,
                   context_bins: int) -> tuple[torch.Tensor, int]:
    support, _, q = pilot.temporal_weights(
        data["time_id"][candidates], data["trial_id"][candidates], anchors,
        time_offset=TIME_OFFSET,
    )
    # Same inverse-CDF positive draw and shared negative pool as the 10-bin run.
    cdf = q.double().cumsum(1)
    draw = torch.rand((len(anchors), 1), dtype=torch.float64, generator=rng) * cdf[:, -1:]
    index = torch.searchsorted(cdf, draw.contiguous(), right=True)
    positives = support.gather(1, index).flatten()
    shared = torch.randperm(len(candidates), generator=rng)[:BATCH_SIZE]
    if len(shared) != BATCH_SIZE:
        raise ValueError("Candidate pool is too small for the shared negative batch")
    return sampled_loss(model, data, candidates, anchors, positives, shared, context_bins)


@torch.inference_mode()
def exact_result(model: nn.Module, data: dict[str, torch.Tensor], candidates: torch.Tensor,
                 anchors: torch.Tensor, context_bins: int):
    z = encode(model, data, candidates, context_bins)
    batch = {key: data[key][candidates] for key in ("time_id", "trial_id")}
    return evaluate_soft(
        z, batch, (), mode="time_soft", time_offset=TIME_OFFSET,
        time_sigma=TIME_SIGMA, temperature=TEMPERATURE, anchor_indices=anchors,
    )


def exact_probes(model: nn.Module, data: dict[str, torch.Tensor], sampler,
                 context_bins: int) -> tuple[dict, list[dict]]:
    rng = torch.Generator().manual_seed(42_002)
    probe_batches = [sampler.sample(BATCH_SIZE, rng) for _ in range(8)]
    digest = hashlib.sha256()
    rows = []
    for batch_index, (candidates, anchors) in enumerate(probe_batches, 1):
        digest.update(candidates.numpy().tobytes())
        digest.update(anchors.numpy().tobytes())
        result = exact_result(model, data, candidates, anchors, context_bins)
        q = result.Q
        entropy = -(q * q.clamp_min(torch.finfo(q.dtype).tiny).log()).sum(1).mean()
        ce = float(result.loss.detach().cpu())
        hq = float(entropy.detach().cpu())
        rows.append(dict(batch=batch_index, anchors=len(anchors), candidates=len(candidates),
                         cross_entropy=ce, entropy_q=hq, kl_q_p=ce - hq))
    summary = dict(
        seed=42_002, batches=len(rows), anchors_per_batch=BATCH_SIZE,
        index_sha256=digest.hexdigest(),
        exact_ce_mean=float(np.mean([row["cross_entropy"] for row in rows])),
        target_entropy_mean=float(np.mean([row["entropy_q"] for row in rows])),
        exact_kl_mean=float(np.mean([row["kl_q_p"] for row in rows])),
        batches_detail=rows,
    )
    return summary, rows


def _baseline_records(train_source_sha256: str) -> tuple[dict, dict, dict]:
    if not BASELINE_MANIFEST.is_file() or not BASELINE_FINAL.is_file():
        raise FileNotFoundError(
            f"Required 10-bin/100ms sampled baseline missing: {BASELINE_MANIFEST}"
        )
    manifest = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    expected = dict(mode="sampled", seed=SEED, split="active_train", steps=STEPS,
                    architecture="transformer", embedding_dimension=4,
                    time_offset=TIME_OFFSET, time_sigma=TIME_SIGMA,
                    embedding_temperature=TEMPERATURE, optimizer="Adam",
                    learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE)
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Existing 10-bin baseline has different training parameters")
    if manifest.get("train_source_sha256") != train_source_sha256:
        raise ValueError("10-bin baseline and active TRAIN source hashes differ")
    if any(sha256(BASELINE / name) != digest
           for name, digest in manifest["artifacts"].items()):
        raise ValueError("Existing 10-bin baseline artifact hash check failed")
    checkpoint = torch.load(BASELINE_FINAL, map_location="cpu", weights_only=True)
    result = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))
    with BASELINE_COMPARISON.open(newline="", encoding="utf-8") as stream:
        comparison = list(csv.DictReader(stream))
    row = next((record for record in comparison
                if record["case"] == "soft_sampled_time_100ms"), None)
    if row is None or "soft_sampled_time_100ms" not in result.get("cases", {}):
        raise ValueError("10-bin baseline held-out score record is missing")
    for path in (BASELINE_RESULTS, BASELINE_COMPARISON, BASELINE_PREDICTIONS):
        if not path.is_file():
            raise FileNotFoundError(path)
    return manifest, checkpoint, dict(csv=row,
        result=result["cases"]["soft_sampled_time_100ms"], manifest=manifest)


def _history_csv(path: Path, history: list[dict]) -> None:
    temporary = path.with_suffix(".partial.csv")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "step", "training_loss", "candidate_union", "encoded_windows", "active_seconds"
        ))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def _save_state(path: Path, *, context_bins: int, config: dict, model: nn.Module,
                optimizer: torch.optim.Optimizer, batch_rng: torch.Generator,
                draw_rng: torch.Generator, history: list[dict], active_seconds: float,
                step: int, status: str) -> None:
    checkpoint = dict(
        mode="sampled", status=status, step=step, context_bins=context_bins,
        active_seconds=active_seconds, config=config, model=model.state_dict(),
        optimizer=optimizer.state_dict(), batch_rng=batch_rng.get_state(),
        draw_rng=draw_rng.get_state(), cpu_rng=torch.get_rng_state(), history=history,
    )
    if DEVICE.type == "cuda":
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state(DEVICE)
    soft_trial_safe._save_checkpoint(path, checkpoint)


def run_fit(context_bins: int, rows, source_hash: str, sampler) -> tuple[nn.Module, dict]:
    folder = OUTPUT / f"context_{context_bins:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    config = dict(
        task="figure3b_soft_time_context_sensitivity",
        population="active", split="active_train", context_bins=context_bins,
        context_ms=context_bins, context_offsets=[-context_bins // 2, context_bins // 2 - 1],
        context_policy="centered; clamp center to valid context within that trial",
        seed=SEED, steps=STEPS, architecture="TemporalTransformerEncoder",
        output_dimension=4, time_offset=TIME_OFFSET, bin_ms=1, time_sigma=TIME_SIGMA,
        embedding_temperature=TEMPERATURE, optimizer="Adam", learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE, negative_pool="512 shared uniform draws from current candidate union",
        device=DEVICE.type, baseline_initialization="same state-dict layout and seed as 10-bin baseline",
    )

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") != config or manifest.get("train_source_sha256") != source_hash:
            raise ValueError(f"Existing context manifest does not match: {folder}")
        for relative, digest in manifest["artifacts"].items():
            if sha256(folder / relative) != digest:
                raise ValueError(f"Existing context artifact hash mismatch: {folder / relative}")
        torch.manual_seed(SEED)
        model = make_model(context_bins)
        state = torch.load(folder / f"step_{STEPS:05d}.pt", map_location=DEVICE, weights_only=True)
        model.load_state_dict(state["model"])
        with (folder / "training_history.csv").open(newline="", encoding="utf-8") as stream:
            history = [{"step": int(row["step"]),
                        "training_loss": float(row["training_loss"]),
                        "candidate_union": int(row["candidate_union"]),
                        "encoded_windows": int(row["encoded_windows"]),
                        "active_seconds": float(row["active_seconds"])}
                       for row in csv.DictReader(stream)]
        return model.eval(), dict(config=config, history=history,
            init_sha256=manifest["init_sha256"], final_sha256=manifest["final_sha256"],
            final_batch_rng_sha256=manifest["final_batch_rng_sha256"],
            final_draw_rng_sha256=manifest["final_draw_rng_sha256"],
            active_seconds=manifest["active_seconds"],
            candidate_union_sequence_match=True, rng_state_match=True)

    state_path = folder / "training_state.json"
    history_path = folder / "training_history.csv"
    baseline_manifest = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))

    torch.manual_seed(SEED)
    model = make_model(context_bins).train()
    init_hash = _model_hash(model)
    if init_hash != baseline_manifest["init_sha256"]:
        raise ValueError(
            f"Context-{context_bins} initial parameters differ from the 10-bin seed-42 baseline"
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch_rng = torch.Generator().manual_seed(SEED)
    draw_rng = torch.Generator().manual_seed(SEED * 1000 + 1)
    history: list[dict] = []
    active_seconds = 0.0
    start_step = 0

    existing_checkpoints = [folder / f"step_{step:05d}.pt" for step in CHECKPOINTS
                            if (folder / f"step_{step:05d}.pt").is_file()]
    if existing_checkpoints:
        resume_path = max(existing_checkpoints, key=lambda path: int(path.stem.split("_")[-1]))
        saved = torch.load(resume_path, map_location=DEVICE, weights_only=True)
        if saved.get("config") != config or saved.get("context_bins") != context_bins:
            raise ValueError(f"Checkpoint config mismatch: {resume_path}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        batch_rng.set_state(saved["batch_rng"].cpu())
        draw_rng.set_state(saved["draw_rng"].cpu())
        torch.set_rng_state(saved["cpu_rng"].cpu())
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), DEVICE)
        history = saved["history"]
        active_seconds = float(saved["active_seconds"])
        start_step = int(saved["step"])
        print(f"context={context_bins} restored update {start_step}/{STEPS}", flush=True)

    data = data_for(rows)
    for step in range(start_step + 1, STEPS + 1):
        tick = time.perf_counter()
        candidates, anchors = sampler.sample(BATCH_SIZE, batch_rng)
        loss, encoded_count = sampled_update(
            model, data, candidates, anchors, draw_rng, context_bins
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        finite = [torch.isfinite(loss)]
        finite.extend(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                      if parameter.grad is not None)
        if not torch.stack(finite).all():
            raise FloatingPointError(f"Nonfinite loss/gradient at update {step}")
        optimizer.step()
        loss_value = float(loss.detach())
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        active_seconds += time.perf_counter() - tick
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Nonfinite loss at update {step}")
        history.append(dict(step=step, training_loss=loss_value,
                            candidate_union=len(candidates), encoded_windows=encoded_count,
                            active_seconds=active_seconds))
        if step in CHECKPOINTS:
            _save_state(folder / f"step_{step:05d}.pt", context_bins=context_bins,
                        config=config, model=model, optimizer=optimizer,
                        batch_rng=batch_rng, draw_rng=draw_rng, history=history,
                        active_seconds=active_seconds, step=step, status="training")
            _history_csv(history_path, history)
            atomic_json(state_path, dict(status="running", context_bins=context_bins,
                step=step, total=STEPS, updated=rat_runner.now(),
                active_seconds=active_seconds, train_source_sha256=source_hash))
        if step in (1, 100) or step % 500 == 0:
            print(f"context={context_bins} update {step}/{STEPS} "
                  f"{DEVICE.type}_seconds={active_seconds:.2f} sampled_ce={loss_value:.6f} "
                  f"encoded={encoded_count}", flush=True)

    final_path = folder / f"step_{STEPS:05d}.pt"
    _save_state(final_path, context_bins=context_bins, config=config, model=model,
                optimizer=optimizer, batch_rng=batch_rng, draw_rng=draw_rng,
                history=history, active_seconds=active_seconds, step=STEPS,
                status="training_complete")
    _history_csv(history_path, history)
    batch_rng_sha = _sha_bytes(batch_rng.get_state())
    draw_rng_sha = _sha_bytes(draw_rng.get_state())
    baseline_history = list(csv.DictReader((BASELINE / "history.csv").open(
        newline="", encoding="utf-8")))
    if [int(row["candidate_union"]) for row in history] != [
        int(row["candidate_union"]) for row in baseline_history
    ]:
        raise ValueError("Candidate-union sequence differs from the 10-bin baseline")
    baseline_checkpoint = torch.load(BASELINE_FINAL, map_location="cpu", weights_only=True)
    same_rng = (torch.equal(batch_rng.get_state(), baseline_checkpoint["batch_rng"])
                and torch.equal(draw_rng.get_state(), baseline_checkpoint["draw_rng"]))
    if not same_rng:
        raise ValueError("Anchor/positive/negative RNG state differs from the 10-bin baseline")
    if batch_rng_sha != baseline_manifest["final_batch_rng_sha256"]:
        raise ValueError("Final anchor RNG digest differs from the 10-bin baseline")

    state = dict(status="training_complete", context_bins=context_bins, step=STEPS,
        updated=rat_runner.now(), train_source_sha256=source_hash,
        init_sha256=init_hash, final_sha256=_model_hash(model),
        final_batch_rng_sha256=batch_rng_sha, final_draw_rng_sha256=draw_rng_sha,
        same_init_as_baseline=True, same_candidate_union_sequence_as_baseline=True,
        same_anchor_positive_negative_rng_state_as_baseline=same_rng,
        active_seconds=active_seconds, updated_context_rows=len(history))
    atomic_json(state_path, state)
    return model.eval(), dict(config=config, history=history,
        init_sha256=init_hash, final_sha256=state["final_sha256"],
        final_batch_rng_sha256=batch_rng_sha, final_draw_rng_sha256=draw_rng_sha,
        active_seconds=active_seconds, candidate_union_sequence_match=True,
        rng_state_match=same_rng)


def _support_record(rows, mask) -> dict:
    ids = rows.source_id[mask]
    return dict(split=rows.split, trials=int(len(np.unique(rows.trial_id[mask]))),
        windows=int(mask.sum()), source_id_sha256=hashlib.sha256(ids.tobytes()).hexdigest())


def _write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_baseline_row(baseline_info: dict, exact_probe: dict) -> dict:
    raw = baseline_info["result"]
    manifest = baseline_info["manifest"]
    return dict(context_bins=10, context_ms=10, case="existing_sampled_100ms_baseline",
        seed=SEED, updates=STEPS, device="cuda", active_seconds=raw["training_seconds"],
        mean_distinct_encoded=raw["mean_distinct_encoded"],
        final100_training_loss=manifest["final100_loss"],
        exact_probe_ce=exact_probe["exact_ce_mean"],
        exact_probe_entropy_q=exact_probe["target_entropy_mean"],
        exact_probe_kl_q_p=exact_probe["exact_kl_mean"],
        **raw["test"])


def _baseline_preflight(train_source_sha256: str, rows: dict) -> tuple[dict, dict, dict]:
    manifest, checkpoint, baseline_info = _baseline_records(train_source_sha256)
    recorded_support = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))["support"]
    for split in ("train", "valid"):
        if recorded_support.get(split, {}).get("sha256") != hashlib.sha256(
            rows[split].source_id[rows[split].valid_mask].tobytes()
        ).hexdigest():
            raise ValueError(f"10-bin baseline {split} support differs from current frozen split")
    return manifest, checkpoint, baseline_info


def _verify_baseline_test_support(test) -> None:
    test_source_id = test.source_id[test.valid_mask]
    with np.load(BASELINE_PREDICTIONS, allow_pickle=False) as old:
        if not np.array_equal(old["test_source_id"], test_source_id):
            raise ValueError("10-bin baseline held-out TEST source IDs differ")


def _write_exact_csv(path: Path, rows: list[dict]) -> None:
    _write_csv(path, rows)


def run(preflight_only: bool = False) -> None:
    if DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the cebra environment")
    torch.set_num_threads(1)
    train_valid = monkey_data.load_train_validation(PROJECT, "active")
    if set(train_valid) != {"train", "valid"}:
        raise ValueError("Expected only frozen active TRAIN and VALID splits before fit/selection")
    train_valid_rows = {key: train_valid[key] for key in ("train", "valid")}
    source_hash = train_valid["train"].provenance["source_sha256"]
    data_train = data_for(train_valid["train"])
    sampler = run_time_soft.TimeSoftSampler(
        data_train["time_id"], data_train["trial_id"],
        time_offset=TIME_OFFSET, time_sigma=TIME_SIGMA,
    )

    baseline_manifest, baseline_checkpoint, baseline_info = _baseline_preflight(
        source_hash, train_valid_rows
    )

    init_hashes = {}
    for context_bins in CONTEXT_BINS:
        torch.manual_seed(SEED)
        model = make_model(context_bins)
        init_hashes[str(context_bins)] = _model_hash(model)
    if any(value != baseline_manifest["init_sha256"] for value in init_hashes.values()):
        raise ValueError("20/40-bin adapters do not match the baseline initial weights")

    if preflight_only:
        boundary_centers = np.flatnonzero(
            np.r_[True, train_valid["train"].trial_id[1:] != train_valid["train"].trial_id[:-1]]
        )
        edge_centers = np.unique(np.r_[0, len(train_valid["train"].neural) - 1,
                                      boundary_centers,
                                      np.maximum(boundary_centers - 1, 0)])
        window_shapes = {}
        cuda_checks = {}
        for context_bins in CONTEXT_BINS:
            windows = context_windows(data_train, edge_centers, context_bins)
            if tuple(windows.shape) != (len(edge_centers), context_bins, 65):
                raise ValueError(f"Invalid context shape for {context_bins} bins")
            window_shapes[str(context_bins)] = list(windows.shape)
            if DEVICE.type == "cuda":
                torch.manual_seed(SEED)
                model = make_model(context_bins).train()
                batch_rng = torch.Generator().manual_seed(SEED)
                draw_rng = torch.Generator().manual_seed(SEED * 1000 + 1)
                candidates, anchors = sampler.sample(BATCH_SIZE, batch_rng)
                torch.cuda.reset_peak_memory_stats(DEVICE)
                loss, count = sampled_update(model, data_train, candidates, anchors,
                                             draw_rng, context_bins)
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not gradients or not torch.stack(
                    [torch.isfinite(loss), *(torch.isfinite(g).all() for g in gradients)]
                ).all():
                    raise FloatingPointError(f"Invalid CUDA forward/backward for {context_bins} bins")
                cuda_checks[str(context_bins)] = dict(
                    loss=float(loss.detach()), windows=count,
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated(DEVICE) / 2**20, 1))
                del loss, gradients, model
        report = dict(status="preflight_only", optimizer_updates=0,
            active_train_rows=len(train_valid["train"].neural),
            valid_rows=int(train_valid["valid"].valid_mask.sum()),
            test_rows="not opened during preflight", contexts=list(CONTEXT_BINS),
            time_offset=TIME_OFFSET, time_sigma=TIME_SIGMA, seed=SEED,
            baseline_initial_sha256=baseline_manifest["init_sha256"],
            initial_hashes=init_hashes, baseline_source_sha256=source_hash,
            context_shapes=window_shapes,
            device=str(DEVICE), cuda_checks=cuda_checks,
            no_cross_trial_contexts=True,
            same_train_valid_support_as_baseline=True)
        print(json.dumps(report, indent=2), flush=True)
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    campaign_state = OUTPUT / "campaign_state.json"
    atomic_json(campaign_state, dict(status="running", pid=__import__("os").getpid(),
        contexts=list(CONTEXT_BINS), completed=[], current=None,
        started=rat_runner.now(), train_source_sha256=source_hash))

    context_results = {}
    models = {}
    probe_records = {}
    decoders = {}
    latent_train = {}
    train_mask = train_valid["train"].valid_mask
    valid_mask = train_valid["valid"].valid_mask
    train_y = train_valid["train"].position_xy[train_mask].astype(np.float64)
    train_direction = train_valid["train"].direction[train_mask]
    valid_y = train_valid["valid"].position_xy[valid_mask].astype(np.float64)

    with FileLock(OUTPUT / "campaign.lock", timeout=0):
        try:
            for context_bins in CONTEXT_BINS:
                state = dict(status="running", pid=__import__("os").getpid(),
                    contexts=list(CONTEXT_BINS), completed=list(context_results),
                    current=context_bins, updated=rat_runner.now(),
                    train_source_sha256=source_hash)
                atomic_json(campaign_state, state)
                model, fit_record = run_fit(context_bins, train_valid["train"], source_hash, sampler)
                models[context_bins] = model
                probes, probe_rows = exact_probes(model, data_train, sampler, context_bins)
                probe_records[context_bins] = probes

                train_centers = np.flatnonzero(train_mask)
                valid_data = data_for(train_valid["valid"])
                valid_centers = np.flatnonzero(valid_mask)
                train_z = encode(model, data_train, train_centers, context_bins).numpy().astype(np.float64)
                valid_z = encode(model, valid_data, valid_centers, context_bins).numpy().astype(np.float64)
                decoder = fit_decoders(train_z, train_y, valid_z, valid_y)
                decoders[context_bins] = decoder
                latent_train[context_bins] = train_z
                folder = OUTPUT / f"context_{context_bins:02d}"
                _write_exact_csv(folder / "exact_loss.csv", probe_rows)
                history = fit_record.pop("history", [])
                fit_record.update(
                    final100_training_loss=float(np.mean(
                        [row["training_loss"] for row in history[-100:]])),
                    mean_distinct_encoded=float(np.mean(
                        [row["encoded_windows"] for row in history])),
                    exact_probe=probes,
                    decoder_selection=dict(method="train-only probes; Ridge alpha selected on VALID position XY R2",
                                           ridge=decoder[2], knn_k=36, distance="cosine"))
                # The full update history is already stored as training_history.csv.
                fit_record["history_rows"] = len(history)
                context_results[context_bins] = dict(fit=fit_record, exact_probe=probes,
                    decoder=decoder[2], train_support=_support_record(train_valid["train"], train_mask),
                    valid_support=_support_record(train_valid["valid"], valid_mask))

            baseline_model = make_model(10).eval()
            baseline_model.load_state_dict(baseline_checkpoint["model"])
            baseline_probe, _ = exact_probes(baseline_model, data_train, sampler, 10)

            # TEST is loaded and evaluated only after both context models and
            # validation-selected decoders are fixed.
            test = monkey_data.load_test_for_export(PROJECT, "active")
            all_rows = {"train": train_valid["train"], "valid": train_valid["valid"], "test": test}
            assert_disjoint(all_rows)
            _verify_baseline_test_support(test)
            test_mask = test.valid_mask
            test_data = data_for(test)
            test_y = test.position_xy[test_mask].astype(np.float64)
            test_direction = test.direction[test_mask]
            test_source_id = test.source_id[test_mask]
            predictions_archive = dict(test_position_xy=test_y, test_direction=test_direction,
                                       test_source_id=test_source_id)
            summary_rows = [_load_baseline_row(baseline_info, baseline_probe)]

            for context_bins in CONTEXT_BINS:
                model = models[context_bins]
                test_z = encode(model, test_data, np.flatnonzero(test_mask), context_bins).numpy().astype(np.float64)
                pred = predictions(decoders[context_bins], test_z, train_y, train_direction)
                test_scores = metrics(test_y, test_direction, *pred)
                predictions_archive.update({
                    f"context_{context_bins}_ridge_xy": pred[0],
                    f"context_{context_bins}_knn36_xy": pred[1],
                    f"context_{context_bins}_knn36_direction": pred[2],
                })
                fit_record = context_results[context_bins]["fit"]
                row = dict(context_bins=context_bins, context_ms=context_bins,
                    case=f"sampled_lag100_context{context_bins}", seed=SEED,
                    updates=STEPS, device=DEVICE.type, active_seconds=fit_record["active_seconds"],
                    mean_distinct_encoded=fit_record["mean_distinct_encoded"],
                    final100_training_loss=fit_record["final100_training_loss"],
                    exact_probe_ce=context_results[context_bins]["exact_probe"]["exact_ce_mean"],
                    exact_probe_entropy_q=context_results[context_bins]["exact_probe"]["target_entropy_mean"],
                    exact_probe_kl_q_p=context_results[context_bins]["exact_probe"]["exact_kl_mean"],
                    **test_scores)
                summary_rows.append(row)
                context_results[context_bins]["test"] = test_scores
                context_results[context_bins]["test_support"] = _support_record(test, test_mask)

            prediction_path = OUTPUT / "heldout_predictions_context20_40.npz"
            np.savez_compressed(prediction_path, **predictions_archive)
            summary_path = OUTPUT / "heldout_comparison_context20_40.csv"
            _write_csv(summary_path, summary_rows)
            result_path = OUTPUT / "results_context20_40.json"
            atomic_json(result_path, dict(
                task="Figure 3B sampled Soft-Time Transformer context-size pilot",
                seed=SEED, lag_ms=TIME_OFFSET, time_sigma_bins=TIME_SIGMA,
                contexts_bins=list(CONTEXT_BINS), embedding_dimension=4,
                training_steps=STEPS, device=DEVICE.type, baseline_10bin=baseline_info["result"],
                contexts={str(k): value for k, value in context_results.items()},
                sources={s: all_rows[s].provenance for s in ("train", "valid", "test")},
                support={s: _support_record(all_rows[s], all_rows[s].valid_mask)
                         for s in ("train", "valid", "test")},
                decoder_protocol=dict(k=36, distance="cosine", ridge_alpha_selected_on="VALID only",
                                      decoder_fit="TRAIN only", evaluation="TEST only"),
                no_test_access_before_decoder_selection=True,
            ))

            baseline_artifacts = {
                "baseline_manifest": sha256(BASELINE_MANIFEST),
                "baseline_checkpoint": sha256(BASELINE_FINAL),
                "baseline_results": sha256(BASELINE_RESULTS),
                "baseline_comparison": sha256(BASELINE_COMPARISON),
                "baseline_predictions": sha256(BASELINE_PREDICTIONS),
            }
            for context_bins in CONTEXT_BINS:
                folder = OUTPUT / f"context_{context_bins:02d}"
                history_path = folder / "training_history.csv"
                exact_path = folder / "exact_loss.csv"
                checkpoint_paths = [folder / f"step_{step:05d}.pt" for step in CHECKPOINTS]
                artifacts = [history_path, exact_path, *checkpoint_paths]
                artifact_hashes = {path.relative_to(folder).as_posix(): sha256(path)
                                   for path in artifacts}
                fit_record = context_results[context_bins]["fit"]
                fit_manifest = dict(
                    task="Figure3B_TimeSoft_context_pilot", population="active",
                    scope="held_out_active_train", split_provenance={
                        s: train_valid[s].provenance for s in ("train", "valid")},
                    config=fit_record["config"], context_bins=context_bins,
                    train_source_sha256=source_hash,
                    baseline_parent={"path": str(BASELINE_MANIFEST.relative_to(PROJECT)),
                                     "manifest_sha256": baseline_artifacts["baseline_manifest"],
                                     "init_sha256": baseline_manifest["init_sha256"]},
                    init_sha256=fit_record["init_sha256"],
                    final_sha256=fit_record["final_sha256"],
                    final_batch_rng_sha256=fit_record["final_batch_rng_sha256"],
                    final_draw_rng_sha256=fit_record["final_draw_rng_sha256"],
                    paired_rng_checks=dict(
                        initial_parameters_equal=True,
                        candidate_union_sequence_equal=True,
                        final_anchor_positive_negative_rng_equal=True,
                        cpu_dropout_stream_matches_gpu_baseline=False if DEVICE.type == "cpu" else None,
                    ),
                    active_seconds=fit_record["active_seconds"],
                    eligible_train_anchors=len(sampler.eligible),
                    train_rows=len(train_valid["train"].neural),
                    input_context=(
                        f"{context_bins} bins; offsets [-{context_bins//2},+{context_bins//2-1}] "
                        "at interior centers; nearest valid center clamped inside the same trial at edges"
                    ),
                    target=dict(mode="time_soft", time_offset_bins=TIME_OFFSET,
                                bin_ms=1, sigma_bins=TIME_SIGMA,
                                shared_uniform_negatives=BATCH_SIZE),
                    optimizer_updates=STEPS, artifacts=artifact_hashes,
                )
                atomic_json(folder / "manifest.json", fit_manifest)

            top_files = [prediction_path, summary_path, result_path]
            verified = {path.relative_to(OUTPUT).as_posix(): sha256(path) for path in top_files}
            verified.update({f"baseline/{name}": digest for name, digest in baseline_artifacts.items()})
            atomic_json(OUTPUT / "verified_sha256.json", verified)
            atomic_json(campaign_state, dict(status="complete", pid=__import__("os").getpid(),
                contexts=list(CONTEXT_BINS), completed=list(CONTEXT_BINS), current=None,
                updated=rat_runner.now(), output=str(OUTPUT), summary=summary_path.name,
                source_sha256=source_hash))
            print(summary_path.read_text(encoding="utf-8"), flush=True)
        except BaseException as exc:
            atomic_json(campaign_state, dict(status="failed", pid=__import__("os").getpid(),
                contexts=list(CONTEXT_BINS), current=state.get("current"),
                updated=rat_runner.now(), error=repr(exc), train_source_sha256=source_hash))
            raise


def main() -> None:
    global DEVICE, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true",
                      help="Check frozen source/baseline/initial weights; zero optimizer updates")
    mode.add_argument("--execute", action="store_true",
                      help="Run the two 10,000-update fits and held-out scoring")
    args = parser.parse_args()
    if args.device == "cuda":
        DEVICE = torch.device("cuda:0")
        OUTPUT = OUTPUT.with_name("transformer_context_20_40_lag100_gpu")
    run(preflight_only=args.preflight_only)


if __name__ == "__main__":
    main()
