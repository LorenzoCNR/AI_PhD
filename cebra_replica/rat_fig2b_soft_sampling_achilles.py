"""Render Achilles Figure 2B Soft-Time and Soft-Hybrid full/sampled fits.

The renderer consumes frozen embeddings only. It leaves the historical 2B
figures and all fit artifacts unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from codice.figura_2c_trial_safe import run_time_soft


OUT = ROOT / "results/figura_2/fig2b/Achilles"
NORM = Normalize(0.0, 1.6)
CEBRA_TIME = ROOT / "reproduction/figure2_bc/full/time/seed_42"
CEBRA_HYBRID = ROOT / "reproduction/figure2_bc/time_position_direction_5d/achilles/seed_42"
REDUCED_ROOT = ROOT / "results/figura_1/fig1d_ext3/stime_soft_time_ridotto_full_recording/fits/achilles"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered(source_id: np.ndarray, embedding: np.ndarray, expected_ids: np.ndarray):
    source_id = np.asarray(source_id, dtype=np.int64).reshape(-1)
    embedding = np.asarray(embedding, dtype=np.float32)
    if embedding.ndim != 2 or len(source_id) != len(embedding) or len(np.unique(source_id)) != len(source_id):
        raise ValueError("Embedding rows need unique, aligned source IDs")
    order = np.argsort(source_id, kind="stable")
    sorted_ids = source_id[order]
    if not np.array_equal(sorted_ids, expected_ids):
        raise ValueError("Embedding does not cover the canonical Achilles support")
    if not np.isfinite(embedding).all():
        raise ValueError("Non-finite embedding")
    return embedding[order]


def read_soft(folder: Path, reduced: bool, expected_ids: np.ndarray,
              expected_trial: np.ndarray, expected_time: np.ndarray, labels: np.ndarray):
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filename = "embedding_full.npz" if reduced else "full_embedding.npz"
    path = folder / filename
    digest = manifest["artifacts"][filename]
    if sha256(path) != digest:
        raise ValueError(f"Soft embedding hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        source_id = np.asarray(archive["source_id"], dtype=np.int64)
        embedding = archive["embedding"]
        trial_id = np.asarray(archive["trial_id"], dtype=np.int64)
        time_id = np.asarray(archive["time_id"], dtype=np.int64)
        row_key = trial_id * 1000000 + time_id
        if len(np.unique(row_key)) != len(row_key):
            raise ValueError(f"Duplicate trial/time rows: {path}")
        z = _ordered(source_id, embedding, expected_ids)
        row_order = np.argsort(source_id, kind="stable")
        if (not np.array_equal(trial_id[row_order], expected_trial)
                or not np.array_equal(time_id[row_order], expected_time)):
            raise ValueError(f"trial/time rows do not match source IDs: {path}")
    config = manifest.get("config", {})
    if config.get("rat") not in (None, "achilles") or config.get("seed") not in (None, 42):
        raise ValueError(f"Unexpected Soft fit config: {manifest_path}")
    if z.shape[1] != 3:
        raise ValueError(f"Expected 3D Soft embedding: {path}")
    return z, labels, dict(path=path, manifest=manifest_path, digest=digest,
                           sampling="512 shared negative candidates drawn from each batch-local candidate union" if reduced
                           else "full candidate union returned by the batch sampler")


def read_cebra(folder: Path, expected_ids: np.ndarray, labels: np.ndarray, dims):
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = folder / "embedding.npz"
    digest = manifest.get("sha256", {}).get("embedding.npz")
    if manifest.get("status") != "complete" or not digest or sha256(path) != digest:
        raise ValueError(f"Invalid CEBRA fit: {folder}")
    with np.load(path, allow_pickle=False) as archive:
        source_id = np.asarray(archive["source_id"], dtype=np.int64)
        order = np.argsort(source_id, kind="stable")
        if not np.array_equal(source_id[order], expected_ids):
            raise ValueError(f"CEBRA support mismatch: {path}")
        z = np.asarray(archive["embedding"], dtype=np.float32)[order]
        if "behavior" in archive.files:
            np.testing.assert_allclose(np.asarray(archive["behavior"])[order], labels, rtol=0, atol=1e-6)
    if z.ndim != 2 or max(dims) >= z.shape[1] or not np.isfinite(z).all():
        raise ValueError(f"Invalid CEBRA embedding dimensions: {path}")
    return z, labels, dict(path=path, manifest=manifest_path, digest=digest,
                           dims=list(dims), parameters=manifest.get("parameters", {}))


def draw(ax, z, labels, dims):
    for direction_column, cmap in ((2, "cool"), (1, "viridis")):
        mask = labels[:, direction_column] == 1
        if not mask.any():
            raise ValueError("Expected both left and right behavior labels")
        ax.scatter(z[mask, dims[0]], z[mask, dims[1]], z[mask, dims[2]],
                   c=labels[mask, 0], cmap=cmap, norm=NORM, s=0.55,
                   linewidths=0, rasterized=True)
    ax.view_init(elev=20, azim=-60)
    ax.tick_params(labelsize=5, pad=0)


def main():
    datasets, input_hashes = run_time_soft.load_recording("achilles", with_behavior=True)
    data = datasets["full"]
    order = np.argsort(np.asarray(data["source_id"], dtype=np.int64), kind="stable")
    expected_ids = np.asarray(data["source_id"], dtype=np.int64)[order]
    expected_trial = np.asarray(data["trial_id"], dtype=np.int64)[order]
    expected_time = np.asarray(data["time_id"], dtype=np.int64)[order]
    labels = np.asarray(data["behavior"], dtype=np.float32)[order]
    if len(expected_ids) != 10178 or labels.shape != (10178, 3) or len(np.unique(expected_ids)) != 10178:
        raise ValueError("Unexpected full Achilles support or behavior labels")
    if not np.isin(labels[:, 1:], (0.0, 1.0)).all() or not np.all(labels[:, 1:].sum(axis=1) == 1):
        raise ValueError("Expected one Left/Right direction indicator per row")

    cebra_specs = [
        ("CEBRA — Time", CEBRA_TIME, (0, 1, 2)),
        ("CEBRA — Time + Position + Direction", CEBRA_HYBRID, (1, 2, 0)),
    ]
    cebra = {title: read_cebra(folder, expected_ids, labels, dims)
             for title, folder, dims in cebra_specs}
    soft_specs = []
    for mode, title in (("time_soft", "Time"), ("time_behavior_soft", "Time + Position + Direction")):
        for architecture in ("cnn", "transformer"):
            for reduced, sample_label in ((False, "full"), (True, "sampled")):
                if reduced:
                    folder = REDUCED_ROOT / mode / architecture / "seed_42"
                else:
                    run_name = (f"full_{architecture}_seed_42" if mode == "time_soft"
                                else f"joint_full_{architecture}_seed_42")
                    folder = ROOT / "results/time_soft/achilles" / run_name
                panel = f"Soft {title} — {architecture.upper()} ({sample_label})"
                soft_specs.append((panel, read_soft(folder, reduced, expected_ids,
                                                    expected_trial, expected_time, labels)))

    provenance = OUT / "PROVENANCE_SOFT_TIME_HYBRID.json"
    outputs = [OUT / "FIGURE2B_ACHILLES_SOFT_TIME_HYBRID_FULL_SAMPLED.png",
               OUT / "FIGURE2B_ACHILLES_SOFT_TIME_HYBRID_FULL_SAMPLED.pdf"]
    if provenance.exists():
        record = json.loads(provenance.read_text(encoding="utf-8"))
        if any(sha256(path) != record["figure_sha256"][path.name] for path in outputs):
            raise ValueError("Existing Figure 2B output hash mismatch")
        print(f"REUSE {OUT}", flush=True)
        return
    if any(path.exists() for path in outputs):
        raise FileExistsError("Partial 2B output exists; refusing to overwrite")

    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=(22, 9))
        panel_rows = [
            ("Time", cebra["CEBRA — Time"], [
                item for item in soft_specs if item[0].startswith("Soft Time —")]),
            ("Time + Position + Direction", cebra["CEBRA — Time + Position + Direction"], [
                item for item in soft_specs if item[0].startswith("Soft Time + Position + Direction —")]),
        ]
        for row, (condition, (cz, cy, cref), soft_row) in enumerate(panel_rows):
            entries = [(f"CEBRA — {condition}", cz, cy, cref["dims"])]
            entries.extend((title, z, y, (0, 1, 2)) for title, (z, y, _) in soft_row)
            for col, (title, z, y, dims) in enumerate(entries):
                ax = fig.add_subplot(2, 5, row * 5 + col + 1, projection="3d")
                draw(ax, z, y, dims)
                ax.set_title(title, fontsize=8, pad=5)
        for x, cmap, label in ((0.925, "cool", "Left"), (0.963, "viridis", "Right")):
            bar = fig.colorbar(ScalarMappable(norm=NORM, cmap=cmap),
                               cax=fig.add_axes([x, 0.30, 0.012, 0.42]), ticks=[0, .5, 1., 1.5])
            bar.ax.tick_params(labelsize=7)
            fig.text(x + .006, .265, label, ha="center", fontsize=8)
        fig.subplots_adjust(left=.02, right=.90, top=.94, bottom=.05, wspace=.06, hspace=.18)
        for path in outputs:
            fig.savefig(path, dpi=260, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    sources = {"prepared_full_behavior_sha256": input_hashes["full"],
               "cebra": {title: {"embedding": str(ref["path"].relative_to(ROOT)),
                                  "sha256": ref["digest"], "dimensions_shown": ref["dims"],
                                  "parameters": ref["parameters"]}
                         for title, (_, _, ref) in cebra.items()},
               "soft": {title: {"embedding": str(ref["path"].relative_to(ROOT)),
                                 "sha256": ref["digest"], "manifest": str(ref["manifest"].relative_to(ROOT)),
                                 "sampling": ref["sampling"]}
                        for title, (_, _, ref) in soft_specs}}
    record = dict(figure="2B", rat="Achilles", seed=42, support_rows=len(expected_ids),
                  support_source_ids_sha256=hashlib.sha256(expected_ids.tobytes()).hexdigest(),
                  plot="native embedding coordinates; actual position in source units mapped to color; Left=cool, Right=viridis",
                  output_dimension="Soft fits are 3D; CEBRA hybrid shows axes 1,2,0 from the frozen 5D paper fit",
                  soft_target_definition="Time-only Q for the Time row. The hybrid row uses 0.5 Q_time + 0.5 Q_behavior; Q_behavior is the existing single Euclidean vector [position, right, left] with equal coordinate weights.",
                  sampler_note="The reduced Soft arm samples up to 512 shared negatives from each batch-local candidate union; it does not sample 512 negatives from the whole recording.",
                  sources=sources,
                  figure_sha256={path.name: sha256(path) for path in outputs})
    provenance.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE {OUT}", flush=True)


if __name__ == "__main__":
    main()
