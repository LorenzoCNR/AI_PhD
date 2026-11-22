from __future__ import annotations

import csv
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "parameter_optimization"
    / "temperature"
    / "achilles"
)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def parse_temperature(value: str) -> float:
    return float(value.replace("p", "."))


def metadata_for(history_path: Path) -> dict:
    relative = history_path.parent.relative_to(RESULTS_DIR)
    task, architecture, condition, temperature_folder, seed_folder = relative.parts
    match = re.fullmatch(
        r"embedding_([0-9p]+)_target_([0-9p]+)", temperature_folder
    )
    if match is None:
        raise ValueError(f"Unrecognized temperature folder: {temperature_folder}")

    config = read_json(history_path.parent / "config.json")
    return {
        "subject": "achilles",
        "task": task,
        "architecture": architecture,
        "condition": condition,
        "shuffle": condition == "shuffle",
        "embedding_temperature": parse_temperature(match.group(1)),
        "metadata_temperature": parse_temperature(match.group(2)),
        "seed": int(seed_folder.removeprefix("seed_")),
        "output_dimension": config.get("output_dimension", 3),
        "run_folder": str(history_path.parent.relative_to(PROJECT_ROOT)),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    histories = sorted(RESULTS_DIR.rglob("training_history.csv"))
    if len(histories) != 108:
        raise RuntimeError(f"Expected 108 training histories, found {len(histories)}")

    history_rows = []
    fixed_rows = []
    periodic_rows = []
    run_summary = []

    for history_path in histories:
        metadata = metadata_for(history_path)
        with history_path.open("r", newline="", encoding="utf-8-sig") as file:
            points = list(csv.DictReader(file))
        if len(points) != 10000:
            raise RuntimeError(f"Expected 10000 updates in {history_path}, found {len(points)}")

        losses = [float(point["train_loss"]) for point in points]
        for point in points:
            update = int(point["update"])
            if update == 1 or update % 500 == 0:
                history_rows.append(
                    {
                        **metadata,
                        "update": update,
                        "train_loss": float(point["train_loss"]),
                    }
                )

        fixed_path = history_path.parent / "FIXED_BATCH_LOSS_DIAGNOSTICS.json"
        for diagnostic in read_json(fixed_path):
            row = {
                **metadata,
                "split": diagnostic["split"],
                "label_source": diagnostic["target"],
            }
            row.update(
                {
                    key: value
                    for key, value in diagnostic.items()
                    if key not in {"split", "target"}
                }
            )
            fixed_rows.append(row)

        periodic_path = history_path.parent / "TRAIN_VALID_DIAGNOSTICS.json"
        if periodic_path.exists():
            for checkpoint in read_json(periodic_path):
                for split in ("train", "valid"):
                    diagnostic = checkpoint[split]
                    row = {
                        **metadata,
                        "update": checkpoint["update"],
                        "split": split,
                        "label_source": (
                            "actual_training_shuffle"
                            if split == "train" and metadata["shuffle"]
                            else "original_labels"
                        ),
                    }
                    row.update(diagnostic)
                    periodic_rows.append(row)

        fixed_by_split = {
            row["split"]: row
            for row in fixed_rows[-3:]
        }
        summary = {
            **metadata,
            "first_train_loss": losses[0],
            "final_train_loss": losses[-1],
            "training_loss_last100": sum(losses[-100:]) / 100,
        }
        for split in ("train", "valid", "test"):
            diagnostic = fixed_by_split[split]
            for key in (
                "loss",
                "target_entropy",
                "kl_gap",
                "Q_effective_neighbors_mean",
                "Q_entropy_mean",
                "Q_top1_mean",
            ):
                summary[f"{split}_{key}"] = diagnostic.get(key)
            summary[f"{split}_label_source"] = diagnostic["label_source"]
        run_summary.append(summary)

    expected_fixed = 108 * 3
    if len(fixed_rows) != expected_fixed:
        raise RuntimeError(f"Expected {expected_fixed} fixed-batch rows, found {len(fixed_rows)}")
    if len(run_summary) != 108:
        raise RuntimeError(f"Expected 108 run summaries, found {len(run_summary)}")

    write_csv(RESULTS_DIR / "TRAINING_LOSS_EVOLUTION_500_STEP.csv", history_rows)
    write_csv(RESULTS_DIR / "FIXED_BATCH_LOSS_DIAGNOSTICS.csv", fixed_rows)
    write_csv(RESULTS_DIR / "TRAIN_VALID_LOSS_EVOLUTION.csv", periodic_rows)
    write_csv(RESULTS_DIR / "LOSS_SUMMARY_BY_RUN.csv", run_summary)

    readme = """# Loss outputs: griglia temperature di Achille

La griglia contiene 108 fit: tre task (Position, Direction, Position+Direction), due architetture (CNN e Transformer), standard e shuffle, tre temperature embedding (0.5, 1, 2) e tre temperature metadata (0.1, 0.5, 1). Ogni fit usa seed 42 e output 3D.

## File

- `LOSS_SUMMARY_BY_RUN.csv`: una riga per fit; include loss train finale e media degli ultimi 100 update, più loss cross-entropy, entropia target e KL gap sui batch fissi train/valid/test.
- `TRAINING_LOSS_EVOLUTION_500_STEP.csv`: curve di training per tutti i 108 fit, al primo update e poi ogni 500 update. I file `training_history.csv` dentro ogni cartella di run mantengono tutti i 10.000 update.
- `TRAIN_VALID_LOSS_EVOLUTION.csv`: diagnostica periodica a ogni 500 update, separata per train e valid. È disponibile per 102 fit; mancano i sei fit CNN con temperature embedding=1 e metadata=0.5 (tutti e tre i task, standard e shuffle). Le diagnostiche fisse train/valid/test sono invece presenti per tutti i fit.
- `FIXED_BATCH_LOSS_DIAGNOSTICS.csv`: 324 righe, tre split per ciascun fit; include cross-entropy (`loss`), entropia target, KL gap, vicinati effettivi e altri campi diagnostici.

## Come leggere standard e shuffle

Nelle run shuffle sono permutate le etichette del solo split train. La diagnostica train usa quindi `actual_training_shuffle`; valid e test usano le etichette originali (`original_labels`). La validazione e il test misurano quanto la rappresentazione appresa con il target permutato si allinea ai target veri.

La cross-entropy grezza cambia anche quando cambia la temperatura metadata perché cambia l'entropia della distribuzione target. Per confrontare quanto resta oltre la difficoltà/entropia del target, leggere insieme `target_entropy` e `kl_gap`; non interpretare la sola `loss` come qualità comparabile tra temperature diverse.
"""
    (RESULTS_DIR / "LOSS_OUTPUTS_README_IT.md").write_text(readme, encoding="utf-8")

    print(
        json.dumps(
            {
                "training_histories": len(histories),
                "training_curve_rows": len(history_rows),
                "fixed_batch_rows": len(fixed_rows),
                "periodic_train_valid_rows": len(periodic_rows),
                "run_summary_rows": len(run_summary),
                "outputs": [
                    "TRAINING_LOSS_EVOLUTION_500_STEP.csv",
                    "FIXED_BATCH_LOSS_DIAGNOSTICS.csv",
                    "TRAIN_VALID_LOSS_EVOLUTION.csv",
                    "LOSS_SUMMARY_BY_RUN.csv",
                    "LOSS_OUTPUTS_README_IT.md",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
