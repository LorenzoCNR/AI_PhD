"""Compare individual behavioral variables using the verified hybrid runner."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import softclt_cebra_achilles_pilot as pilot


grid = pilot.grid
OUTPUT = pilot.OUTPUT / "shuffle_per_target"
TARGETS = ("position", "direction")
CONDITIONS = ("hybrid_real", "hybrid_shuffle")


class DiscreteDirectionSampler:
    """Draw uniformly from TRAIN windows of the anchor's direction, excluding self."""

    def __init__(self, direction):
        _, self.labels = np.unique(direction, return_inverse=True)
        groups = [np.flatnonzero(self.labels == label) for label in np.unique(self.labels)]
        self.counts = np.asarray([len(group) for group in groups])
        if self.counts.min() < 2:
            raise ValueError("Every direction requires another eligible candidate")
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.indices = np.concatenate(groups)
        self.ranks = np.empty(len(self.labels), dtype=np.int64)
        for group in groups:
            self.ranks[group] = np.arange(len(group))

    def sample(self, anchors, generator):
        anchor_ids = anchors.numpy()
        labels = self.labels[anchor_ids]
        eligible_counts = self.counts[labels] - 1
        ranks = (torch.rand(len(anchors), generator=generator, dtype=torch.float64).numpy()
                 * eligible_counts).astype(np.int64)
        ranks += ranks >= self.ranks[anchor_ids]
        return torch.from_numpy(self.indices[self.starts[labels] + ranks])


def prepare_target(train, source, target, device):
    perm_path = grid.OUTPUT / "achilles/shared" / f"{target}_TRAIN_PERMUTATION.npz"
    with np.load(perm_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["recipient_source_id"], source["source_id"])
        shuffled = pilot.diagnostic.restrict_permutation(archive["permutation"], train.keep)
    samplers = {}
    for case, indices in zip(CONDITIONS, (train.keep, shuffled)):
        if target == "position":
            # One common discrete category gives CEBRA's continuous nearest-position query.
            samplers[case] = pilot.TrialSafeMixedSampler(
                torch.from_numpy(source["position"][indices]), torch.zeros(len(indices), dtype=torch.long),
                train.temporal, device,
            )
        else:
            samplers[case] = DiscreteDirectionSampler(source["direction"][indices])
    source_file = Path(__file__)
    provenance = dict(
        **train.provenance, active_behavior=target, target_permutation=dict(
            source=str(perm_path), sha256=grid.sha256(perm_path),
            strict_mapping_hash=grid.config_hash(shuffled.tolist())),
        target_runner_sha256=grid.sha256(source_file),
    )
    return replace(train, behavior=samplers, shuffled=shuffled, provenance=provenance)


def configuration(target, case, updates=pilot.UPDATES):
    params = pilot.configuration(32, case, updates)
    params.update(
        active_behavior=target,
        behavior_sampler=("continuous time_delta: strict within-trial donors at +10; nearest position; exclude self"
                          if target == "position" else "uniform same-direction positive, excluding self"),
    )
    return params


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
    train = pilot.prepare_train(device)
    source = grid.read_subject("achilles", ("train",))["train"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    total = len(TARGETS) * len(CONDITIONS)
    completed = 0
    for target in TARGETS:
        target_train = prepare_target(train, source, target, device)
        for case in CONDITIONS:
            folder = OUTPUT / target / case
            grid.atomic_json(OUTPUT / "STATE.json", dict(completed=completed, total=total, target=target, case=case))
            print(f"Starting {target} / {case}", flush=True)
            pilot.fit(folder, target_train, configuration(target, case), device)
            completed += 1
    grid.atomic_json(OUTPUT / "STATE.json", dict(completed=completed, total=total, target=None, case=None))


if __name__ == "__main__":
    main()
