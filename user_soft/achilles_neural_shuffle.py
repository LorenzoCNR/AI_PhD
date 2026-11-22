"""Train the existing Achilles Soft objective with permuted TRAIN windows."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from . import temperature_grid_achilles_runner as grid


OUTPUT = grid.OUTPUT.parent / "neural_shuffle" / "achilles"
SHUFFLE_SEED = 20261118
EMBEDDING_TEMPERATURE = 0.5
TARGET_TEMPERATURE = 0.1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_path(config, role):
    return grid.OUTPUT / grid.cell_id({**config, "shuffle": role == "shuffle"})


def summarize(folder, embedding, train, fit_labels, config, role, target_permutation):
    keep = train["valid_mask"]
    subset = embedding[keep]
    coverage = grid.spherical_coverage(subset)
    shape = grid.geometry(subset)
    with threadpool_limits(limits=2):
        nearest = NearestNeighbors(n_neighbors=36, metric="cosine", n_jobs=2).fit(subset)
        neighbors = nearest.kneighbors(return_distance=False)
    manifest = read_json(folder / "FIT_MANIFEST.json")
    row = dict(target=config["target"], condition=role, train_rows=len(subset),
               embedding_tau=config["embedding_temperature"], target_tau=config["metadata_temperature"],
               seed=config["seed"], position_r2_original="", direction_balanced_accuracy_original="",
               position_r2_fit_labels="", direction_balanced_accuracy_fit_labels="",
               sphere_occupancy_pct=100 * coverage["equal_area_occupancy_fraction"],
               sphere_entropy_pct=100 * coverage["equal_area_entropy_fraction"],
               near_antipodal_pct=100 * coverage["near_antipodal_pair_fraction_cos_le_minus_0p9"],
               cap95_deg=shape["cap95_radius_deg_about_mean"], resultant_R=shape["resultant_length"],
               loss_first_update=manifest["history_first"], loss_last100_mean=manifest["history_last100_mean"],
               folder=str(folder.relative_to(grid.ROOT)))
    for key, labels in fit_labels.items():
        for label_role, values in (("original", labels), ("fit_labels", labels[target_permutation])):
            valid = values[keep]
            if key == "position":
                row[f"position_r2_{label_role}"] = r2_score(valid, valid[neighbors].mean(axis=1))
            else:
                predicted = np.asarray([np.bincount(valid[ix]).argmax() for ix in neighbors])
                row[f"direction_balanced_accuracy_{label_role}"] = balanced_accuracy_score(valid, predicted)
    return row


def reference_rows(config, train):
    labels = {spec["key"]: train[spec["key"]] for spec in config["metadata_specs"]}
    for role in ("observed", "shuffle"):
        folder = reference_path(config, role)
        reference = read_json(folder / "FIT_MANIFEST.json")["config"]
        assert all(value == reference[key] for key, value in config.items() if key != "shuffle")
        permutation = np.arange(len(train["source_id"]))
        if role == "shuffle":
            path = grid.OUTPUT / "achilles" / "shared" / f"{config['target']}_TRAIN_PERMUTATION.npz"
            with np.load(path, allow_pickle=False) as archive:
                assert np.array_equal(train["source_id"], archive["recipient_source_id"])
                permutation = archive["permutation"]
        with np.load(folder / "train_embedding.npz", allow_pickle=False) as archive:
            for key in ("source_id", "trial_id", "time_id", "valid_mask"):
                assert np.array_equal(train[key], archive[key])
            embedding = archive["embedding"]
        yield summarize(folder, embedding, train, labels, config,
                        "standard" if role == "observed" else "label_shuffle", permutation)


def main():
    expected_env = Path("C:/Users/loren/miniconda3/envs/cebra/python.exe")
    if Path(sys.executable).resolve() != expected_env.resolve() or not torch.cuda.is_available():
        raise RuntimeError("Run with the cebra Python interpreter and CUDA.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    configs = [c for c in grid.configurations()
               if not c["shuffle"] and c["architecture"] == "cnn"
               and c["embedding_temperature"] == EMBEDDING_TEMPERATURE
               and c["metadata_temperature"] == TARGET_TEMPERATURE]
    assert len(configs) == 3
    data = grid.read_subject("achilles", ("train", "valid"))
    train = data["train"]
    n = len(train["source_id"])
    permutation = np.random.default_rng(SHUFFLE_SEED).permutation(n)
    inverse = np.argsort(permutation)
    assert np.array_equal(permutation[inverse], np.arange(n))
    prepared = train["prepared"]
    windows = prepared["windows"][torch.from_numpy(permutation)]
    data["train"] = {**train, "prepared": {**prepared, "windows": windows}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / "RUNNING.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    state = dict(status="running", total=len(configs), completed=0, pid=os.getpid(),
                 python=sys.executable, gpu=torch.cuda.get_device_name(device))
    state_path = OUTPUT / "STATE.json"
    try:
        plan = dict(configurations=configs, permutation_seed=SHUFFLE_SEED,
                    shuffle="TRAIN: fixed global permutation of prebuilt neural windows; metadata stays in place",
                    summary_support="strict trial interior of donor windows; self excluded from in-sample kNN36",
                    split_inputs={key: value["provenance"] for key, value in data.items()},
                    permutation_hash=grid.config_hash(permutation.tolist()),
                    code_hashes={str(Path(p).relative_to(grid.ROOT)): grid.sha256(p) for p in
                                 (__file__, grid.__file__, grid.trial_soft.__file__,
                                  Path(grid.__file__).with_name("loss.py"))},
                    fixed_rows=int(np.sum(permutation == np.arange(n))),
                    cross_trial_rows=int(np.sum(train["trial_id"] != train["trial_id"][permutation])))
        plan_path = OUTPUT / "PLAN.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise RuntimeError("The recorded inputs or configuration changed.")
        grid.atomic_json(plan_path, plan)
        grid.save_npz(OUTPUT / "TRAIN_WINDOW_PERMUTATION.npz",
                      permutation=permutation, inverse=inverse, recipient_source_id=train["source_id"],
                      donor_source_id=train["source_id"][permutation], recipient_trial_id=train["trial_id"],
                      donor_trial_id=train["trial_id"][permutation], recipient_time_id=train["time_id"],
                      donor_time_id=train["time_id"][permutation])
        signature = grid.config_hash(plan)
        rows = []
        for config in configs:
            target = config["target"]
            folder = OUTPUT / target
            state.update(target=target, step=0, max_updates=config["max_updates"])
            grid.atomic_json(state_path, state)

            def progress(step, loss, reused=False):
                state.update(step=step, loss=loss)
                grid.atomic_json(state_path, state)
                print(f"{target} {step}/{config['max_updates']} loss={loss:.5f}", flush=True)

            model, _, fit = grid.fit_cell(folder, config, data, None, signature, device, progress)
            assert fit["new_optimizer_updates"] == config["max_updates"]
            model.eval()
            with torch.inference_mode():
                embedding = np.concatenate([grid.trial_soft._encode(model, batch.to(device)).cpu().numpy()
                                            for batch in prepared["windows"].split(512)])
            assert embedding.shape == (n, 3) and np.isfinite(embedding).all()
            assert np.allclose(np.linalg.norm(embedding, axis=1), 1., atol=2e-5)
            grid.save_npz(folder / "train_embedding.npz", embedding=embedding, embedding_unit=embedding,
                          **{k: train[k] for k in ("position", "direction", "source_id", "trial_id",
                                                    "time_id", "valid_mask")},
                          fit_label_source_id=train["source_id"][inverse],
                          fit_position=train["position"][inverse], fit_direction=train["direction"][inverse])
            labels = {spec["key"]: train[spec["key"]] for spec in config["metadata_specs"]}
            rows.extend(reference_rows(config, train))
            rows.append(summarize(folder, embedding, train, labels, config, "neural_shuffle", inverse))
            grid.write_csv(OUTPUT / "TRAIN_COMPARISON.csv", rows)
            state["completed"] += 1
            grid.atomic_json(state_path, state)
            del model
        state.update(status="complete", target=None)
        grid.atomic_json(state_path, state)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        grid.atomic_json(state_path, state)
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
