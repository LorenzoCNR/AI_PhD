"""Add full-recording Soft-Time lag 10/100 ms to the verified Figure 3B baselines."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_figure3b_comparison as paper_plot


PROJECT = Path(__file__).resolve().parents[2]
PAPER = PROJECT / "results/monkey_figure3_paper_v1"
OUTPUT = PROJECT / "results/figura_3/b/plot"
SOFT_10 = PROJECT / "results/figura_3/b/stime/soft_time"
SOFT_100 = SOFT_10 / "full_recording_offset_100ms"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_soft(folder: Path, expected_keys: np.ndarray):
    manifest_path = folder / "manifest.json"
    record = json.loads(manifest_path.read_text(encoding="utf-8"))
    embedding_path = folder / "full_embedding.npz"
    expected_hash = record.get("artifacts", {}).get("full_embedding.npz")
    if not expected_hash or sha256(embedding_path) != expected_hash:
        raise ValueError(f"Soft full-active embedding hash mismatch: {embedding_path}")
    with np.load(embedding_path, allow_pickle=False) as archive:
        embedding = np.asarray(archive["embedding"], dtype=np.float32)
        direction = np.asarray(archive["direction"], dtype=np.int64).reshape(-1)
        trial = np.asarray(archive["trial_id"], dtype=np.int64).reshape(-1)
        time = np.asarray(archive["time_id"], dtype=np.int64).reshape(-1)
    if not all(len(array) == len(embedding) for array in (direction, trial, time)):
        raise ValueError(f"Soft metadata length mismatch: {embedding_path}")
    keys = trial * 600 + time
    if len(np.unique(keys)) != len(keys):
        raise ValueError(f"Duplicate trial/time rows: {embedding_path}")
    order = np.argsort(keys, kind="stable")
    if not np.array_equal(keys[order], expected_keys):
        raise ValueError(f"Soft trial/time support differs from Figure 3B: {embedding_path}")
    embedding, direction = embedding[order], direction[order]
    if embedding.shape != (len(expected_keys), 4) or not np.isfinite(embedding).all():
        raise ValueError(f"Unexpected Soft embedding values/shape: {embedding_path}")
    return embedding, direction, dict(embedding=embedding_path, manifest=manifest_path,
                                      sha256=expected_hash, config=record["config"])


def plot_trajectories(axis, embedding, direction, trial_length=600, dims=(0, 1)):
    trials = embedding.reshape(-1, trial_length, embedding.shape[1])
    labels = direction.reshape(-1, trial_length)[:, 0]
    if not np.all(direction.reshape(-1, trial_length) == labels[:, None]):
        raise ValueError("Direction changed within a trial")
    for direction_id in range(8):
        selected = trials[labels == direction_id]
        if not len(selected):
            raise ValueError(f"Missing direction {direction_id}")
        mean = selected.mean(axis=0)
        axis.plot(mean[:, dims[0]], mean[:, dims[1]],
                  color=paper_plot.DIRECTION_COLORS[direction_id], linewidth=2.2)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def main():
    baseline = PAPER / "stage02_embedding"
    other = PAPER / "stage02_embedding_baselines"
    specs = [
        ("CEBRA\nDirection", baseline / "figure3b_e_active_target_4d/seed_42/all_trials.npz",
         "embedding_raw", baseline / "figure3b_e_active_target_4d/seed_42/EMBEDDING_PROVENANCE.json", (2, 0), False),
        ("conv-piVAE\nq(z|x, direction)", other / "conv_pivae/seed_42/all_trials.npz",
         "with_label_raw", other / "conv_pivae/seed_42/EMBEDDING.json", (2, 3), True),
        ("CEBRA\nTime", baseline / "figure3b_active_time_4d/seed_42/all_trials.npz",
         "embedding_raw", baseline / "figure3b_active_time_4d/seed_42/EMBEDDING_PROVENANCE.json", (0, 1), False),
        ("t-SNE", other / "opentsne/seed_42/all_trials.npz",
         "embedding_raw", other / "opentsne/seed_42/EMBEDDING.json", (0, 1), True),
        ("UMAP", other / "umap/seed_42/all_trials.npz",
         "embedding_raw", other / "umap/seed_42/EMBEDDING.json", (0, 1), True),
    ]
    trial_record = json.loads(paper_plot.TRIAL_PROVENANCE.read_text(encoding="utf-8"))
    active_trial_ids = np.asarray(
        trial_record["session_trial_indices_by_split"]["active"]["all"], dtype=np.int64)
    trial_length = int(trial_record["trial_length_bins"])
    expected_keys = np.sort(np.repeat(active_trial_ids, trial_length) * trial_length
                            + np.tile(np.arange(trial_length, dtype=np.int64), len(active_trial_ids)))
    paper = [paper_plot.read(path, key, manifest, ordinal, active_trial_ids, trial_length, expected_keys)
             for _, path, key, manifest, _, ordinal in specs]
    if not all(np.array_equal(item[2], paper[0][2]) for item in paper):
        raise ValueError("Paper baselines do not share the audited Figure 3B support")
    if not all(np.array_equal(item[1], paper[0][1]) for item in paper):
        raise ValueError("Paper baselines do not share direction labels")

    soft_specs = []
    for lag, root in ((10, SOFT_10), (100, SOFT_100)):
        for architecture in ("cnn", "transformer"):
            folder = root / architecture / "seed_42"
            soft_specs.append((f"Soft-Time {lag} ms\n{architecture.upper()}",
                               *read_soft(folder, expected_keys)))
    if any(not np.array_equal(item[2], paper[0][1]) for item in soft_specs):
        raise ValueError("Soft and paper direction labels are not aligned")

    stem = OUTPUT / "Figure_3b_paper_plus_Soft_Time_10_100ms"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    provenance_path = stem.with_name(stem.name + "_PROVENANCE.json")
    if provenance_path.exists() and png.is_file() and pdf.is_file():
        record = json.loads(provenance_path.read_text(encoding="utf-8"))
        if sha256(png) != record["figures"][png.name] or sha256(pdf) != record["figures"][pdf.name]:
            raise ValueError("Existing expanded Figure 3B output hash mismatch")
        print(f"REUSE {stem}", flush=True)
        return
    if png.exists() or pdf.exists():
        raise FileExistsError(f"Partial Figure 3B plot already exists: {stem}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}):
        figure = plt.figure(figsize=(24, 9.6))
        grid = figure.add_gridspec(2, 20)
        paper_axes = [figure.add_subplot(grid[0, 4 * i:4 * (i + 1)]) for i in range(5)]
        soft_axes = [figure.add_subplot(grid[1, 2 + 4 * i:2 + 4 * (i + 1)]) for i in range(4)]
        # Keep the coordinate selections used by the official-style 3B panels.
        for axis, spec, (embedding, direction, _, _) in zip(paper_axes, specs, paper):
            title, _, _, _, dims, _ = spec
            plot_trajectories(axis, embedding, direction, trial_length, dims=dims)
            axis.set_title(title, fontsize=14, pad=10)
        for axis, (title, embedding, direction, _) in zip(soft_axes, soft_specs):
            plot_trajectories(axis, embedding, direction, trial_length, dims=(0, 1))
            axis.set_title(title, fontsize=14, pad=10)
        figure.subplots_adjust(left=.015, right=.99, top=.96, bottom=.025, wspace=.05, hspace=.22)
        figure.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
        figure.savefig(pdf, bbox_inches="tight", facecolor="white")
        plt.close(figure)

    provenance = dict(figure="3B", source_plot="verified 5-method full-active Figure 3B baseline",
                      support="193 active trials × 600 bins; aligned exactly by trial_id/time_id",
                      seeds={"paper_methods": 42, "soft_time": 42},
                      soft_fit="full active recording; 4D embeddings; 10,000 updates; same 10-bin Offset10 input context",
                      soft_time_offsets_ms={"offset10": 10, "offset100": 100},
                      paper_methods={spec[0]: {"embedding": str(spec[1].relative_to(PROJECT)),
                                              "sha256": result[3]}
                                     for spec, result in zip(specs, paper)},
                      soft_methods={title: {"embedding": str(ref["embedding"].relative_to(PROJECT)),
                                            "sha256": ref["sha256"], "manifest": str(ref["manifest"].relative_to(PROJECT)),
                                            "config": ref["config"]}
                                    for title, _, _, ref in soft_specs},
                      figures={png.name: sha256(png), pdf.name: sha256(pdf)})
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE {stem}", flush=True)


if __name__ == "__main__":
    main()
