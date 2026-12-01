"""Fit full-active 100 ms Soft-Time encoders for Figure 3B.

Reuses the verified Figure 3B data preparation and original Soft-Time loss.
The existing 10 ms fits and runner are not changed.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from user_soft.rat_runner import atomic_json, now

from . import run_time_soft
from .prepare_data import PROJECT, sha256
from .run_achilles_time_soft_2d import write_csv
from .run_monkey_time_soft_3b import ARCHITECTURES, MILESTONES, prepare


TIME_OFFSET = 100  # Monkey data are binned at 1 ms.
TIME_SIGMA = 2.0
SEED = 42
STEPS = 10000
BATCH_SIZE = 512
EMBEDDING_DIM = 4
OUTPUT = PROJECT / "results/figura_3/b/stime/soft_time/full_recording_offset_100ms"


def run_fit(architecture: str, prepared, metadata, source_digest: str):
    folder = OUTPUT / architecture / f"seed_{SEED}"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if manifest.is_file():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if (record["source_sha256"] != source_digest
                or record["config"]["time_offset"] != TIME_OFFSET
                or any(sha256(folder / name) != digest
                       for name, digest in record["artifacts"].items())):
            raise ValueError(f"Completed 100 ms fit changed or has wrong provenance: {folder}")
        print(f"REUSE {architecture} 100ms", flush=True)
        return record

    checkpoint = folder / "checkpoint.pt"
    print(f"START {architecture} lag={TIME_OFFSET} bins, seed={SEED}, d={EMBEDDING_DIM}", flush=True)
    torch.cuda.synchronize(0)
    started = time.perf_counter()
    model, config, losses, eligible = run_time_soft.fit(
        prepared, steps=STEPS, batch_size=BATCH_SIZE, seed=SEED,
        architecture=architecture, embedding_dim=EMBEDDING_DIM,
        checkpoint_path=checkpoint, device="cuda:0", scope="full",
        checkpoint_steps=MILESTONES, time_offset=TIME_OFFSET, time_sigma=TIME_SIGMA)
    torch.cuda.synchronize(0)
    fit_seconds = time.perf_counter() - started
    expected_eligible = 193 * (600 - TIME_OFFSET)
    if eligible != expected_eligible or len(losses) != STEPS or not np.isfinite(losses).all():
        raise ValueError(f"Invalid training history/support for {architecture}: eligible={eligible}")

    embedding = folder / "full_embedding.npz"
    run_time_soft.export(model, prepared, embedding, metadata=metadata)
    with np.load(embedding, allow_pickle=False) as archive:
        z = archive["embedding_unit"]
        if z.shape != (115800, EMBEDDING_DIM) or not np.isfinite(z).all():
            raise ValueError(f"Invalid embedding shape or values: {architecture}")
        if not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-6):
            raise ValueError(f"Embedding is not unit normalized: {architecture}")
        for key in run_time_soft.ROW_FIELDS:
            np.testing.assert_array_equal(archive[key], prepared[key].numpy())
        for key, values in metadata.items():
            np.testing.assert_array_equal(archive[key], values)

    history = folder / "training_history.csv"
    write_csv(history, [dict(update=index, train_loss=value)
                        for index, value in enumerate(losses, 1)])
    artifacts = [checkpoint, embedding, history,
                 *(folder / "checkpoints" / f"step_{step:05}.pt" for step in MILESTONES)]
    artifact_hashes = {path.relative_to(folder).as_posix(): sha256(path) for path in artifacts}
    record = dict(figure="3b", population="active", scope="full_recording_descriptive",
                  held_out=False, rat="monkey", architecture=architecture,
                  config=config, updates=STEPS, trials=193, train_rows=115800,
                  bin_ms=1, time_offset_bins=TIME_OFFSET, time_offset_ms=TIME_OFFSET,
                  time_sigma_bins=TIME_SIGMA,
                  input_windows="the same 10-bin Offset10 neural context as the existing 10 ms fits",
                  behavior="direction and position exported for plotting only",
                  eligible_train_anchors=eligible, fit_seconds=fit_seconds,
                  source="data/monkey_reaching_preload_smth_40/active_all.jl",
                  source_sha256=source_digest, artifacts=artifact_hashes)
    atomic_json(manifest, record)
    print(f"COMPLETE {architecture} 100ms, {fit_seconds:.1f}s", flush=True)
    return record


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The matched full-recording Figure 3B fit requires CUDA")
    torch.set_num_threads(4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    state_path = OUTPUT / "campaign_state.json"
    with FileLock(OUTPUT / "campaign.lock", timeout=0):
        state = dict(status="preparing", pid=os.getpid(), total=len(ARCHITECTURES),
                     completed=0, current=None, updated=now())
        atomic_json(state_path, state)
        try:
            prepared, metadata, source_digest = prepare()
            for architecture in ARCHITECTURES:
                state.update(status="running", current=architecture, updated=now())
                atomic_json(state_path, state)
                run_fit(architecture, prepared, metadata, source_digest)
                state.update(completed=state["completed"] + 1, updated=now())
                atomic_json(state_path, state)
                torch.cuda.empty_cache()
        except BaseException as error:
            atomic_json(state_path, dict(state, status="failed", error=repr(error), updated=now()))
            raise
        atomic_json(state_path, dict(state, status="complete", current=None, updated=now()))


if __name__ == "__main__":
    main()
