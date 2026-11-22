"""Audit generated Achilles stock-CEBRA fits and read-only existing-Soft plots."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from prepare_data import DEFAULT_OUTPUT, sha256

ROOT = DEFAULT_OUTPUT / "Achilles_CEBRA_sample"
SOFT_ROOT = DEFAULT_OUTPUT
SCOPES = ("split", "full")
CONDITIONS = (
    "position", "direction", "position_direction",
    "position_shuffled", "direction_shuffled", "position_direction_shuffled",
)
MODEL_MAP = {
    "cebra_stock": (ROOT, "cebra_cnn"),
    "soft_cnn": (SOFT_ROOT, "soft_stable_cnn"),
    "soft_transformer": (SOFT_ROOT, "soft_stable_transformer"),
}
LABELS = {
    "position": "Position",
    "direction": "Direction",
    "position_direction": "Position + Direction",
    "position_shuffled": "Position shuffled",
    "direction_shuffled": "Direction shuffled",
    "position_direction_shuffled": "Position + Direction shuffled",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_comparison_inputs(scope: str, summary: dict) -> dict:
    checks = {}
    for relative, expected_hash in summary["inputs"].items():
        parts = relative.split("/")
        if len(parts) < 6 or parts[0] != "source_fit":
            raise ValueError(f"unexpected comparison input key: {relative}")
        _, item_scope, rat, model_id, condition, filename = parts
        if item_scope != scope or rat != "achilles" or model_id not in MODEL_MAP:
            raise ValueError(f"unexpected comparison source identity: {relative}")
        root, fit_id = MODEL_MAP[model_id]
        path = root / "fits" / item_scope / rat / fit_id / condition / filename
        manifest_path = root / "fits" / item_scope / rat / fit_id / condition / "manifest.json"
        manifest = read_json(manifest_path)
        if (manifest.get("scope"), manifest.get("rat"), manifest.get("model"), manifest.get("condition")) != (
            item_scope, rat, fit_id, condition
        ):
            raise ValueError(f"source fit identity mismatch: {manifest_path}")
        actual_hash = sha256(path) if path.is_file() else "missing"
        artifact_hash = None if filename == "manifest.json" else manifest.get("artifacts", {}).get(filename)
        artifact_match = None if filename == "manifest.json" else artifact_hash == expected_hash
        checks[relative] = {
            "path": str(path),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "match": actual_hash == expected_hash,
            "manifest_artifact_sha256": artifact_hash,
            "manifest_artifact_match": artifact_match,
        }
        if actual_hash != expected_hash or (filename != "manifest.json" and not artifact_match):
            raise ValueError(f"comparison source hash differs from fit manifest or render snapshot: {path}")
    return checks


def verify_comparison_outputs(scope: str) -> dict:
    folder = ROOT / "comparison_with_existing_soft" / scope / "achilles"
    expected = read_json(folder / "comparison_complete.json")
    checks = {}
    for relative, expected_hash in expected.items():
        path = folder / relative
        actual_hash = sha256(path) if path.is_file() else "missing"
        checks[relative] = {"expected_sha256": expected_hash, "actual_sha256": actual_hash,
                            "match": actual_hash == expected_hash}
        if actual_hash != expected_hash:
            raise ValueError(f"comparison output hash mismatch: {path}")
    return checks


def main() -> None:
    state = read_json(ROOT / "CAMPAIGN_STATE.json")
    if state.get("status") != "complete" or state.get("done") != 12:
        raise RuntimeError("expected 12 completed CEBRA fits")
    soft_input_checks, output_checks = {}, {}
    decoding_frames = []
    for scope in SCOPES:
        folder = ROOT / "comparison_with_existing_soft" / scope / "achilles"
        summary = read_json(folder / "comparison_summary.json")
        soft_input_checks[scope] = verify_comparison_inputs(scope, summary)
        output_checks[scope] = verify_comparison_outputs(scope)
        if scope == "split":
            decoding_frames.append(pd.read_csv(folder / "heldout_direction_decoding.csv"))

    decoding = pd.concat(decoding_frames, ignore_index=True)
    table = decoding.pivot(index="condition", columns="model", values="test_balanced_accuracy")
    table = table.reindex(CONDITIONS).rename(columns={
        "cebra_stock": "CEBRA_stock",
        "soft_cnn": "Soft_CNN_existing",
        "soft_transformer": "Soft_Transformer_existing",
    })
    table["CEBRA_minus_Soft_CNN"] = table["CEBRA_stock"] - table["Soft_CNN_existing"]
    table["CEBRA_minus_Soft_Transformer"] = table["CEBRA_stock"] - table["Soft_Transformer_existing"]
    table.insert(0, "condition_label", [LABELS[name] for name in table.index])
    table.index.name = "condition"
    table.reset_index().to_csv(ROOT / "TABLE_CEBRA_VS_SOFT_HELDOUT_TEST.csv",
                               index=False, float_format="%.6f")

    comparison_input_count = sum(len(value) for value in soft_input_checks.values())
    manifest_artifact_count = sum(
        1 for scope_checks in soft_input_checks.values()
        for value in scope_checks.values() if value["manifest_artifact_match"] is True
    )
    soft_input_count = sum(
        1
        for scope_checks in soft_input_checks.values()
        for key in scope_checks
        if "/soft_cnn/" in key or "/soft_transformer/" in key
    )
    audit = {
        "status": "pass",
        "fit_scope": "CEBRA only; no Soft model fitting or changes",
        "cebra_fit_count": 12,
        "soft_comparison": "read-only embeddings, training histories, manifests and decoder outputs",
        "comparison_input_file_count_verified": comparison_input_count,
        "comparison_fit_manifest_artifact_hash_checks": manifest_artifact_count,
        "soft_source_artifact_count_verified": soft_input_count,
        "all_comparison_sources_match_recorded_hashes": True,
        "comparison_output_hashes_verified": sum(len(value) for value in output_checks.values()),
        "scopes": {
            scope: {
                "soft_sources": soft_input_checks[scope],
                "comparison_outputs": output_checks[scope],
            }
            for scope in SCOPES
        },
    }
    write_json(ROOT / "COMPARISON_INPUT_HASH_AUDIT.json", audit)

    table_rows = []
    for condition in CONDITIONS:
        table_rows.append(
            f"| {LABELS[condition]} | {table.loc[condition, 'CEBRA_stock']:.3f} "
            f"| {table.loc[condition, 'Soft_CNN_existing']:.3f} "
            f"| {table.loc[condition, 'Soft_Transformer_existing']:.3f} |"
        )
    report = """# Audit — Achilles CEBRA stock sampler

## Campagna

Sono stati completati 12 fit CEBRA: sei condizioni (Position, Direction, Position + Direction e i tre shuffle) in split e full. I fit usano CEBRA 0.5.0 stock, 3D, 10.000 update, batch 512, offset10-model, 32 unita nascoste, Adam con learning rate 0.0003, InfoNCE/cosine, temperatura 1 e `time_delta=10`. Tutti i fit sono su CUDA; i manifest e gli hash degli artefatti sono verificati.

## Campionamento stock CEBRA

Le label continue float32 selezionano `ContinuousDataLoader` e `TimedeltaDistribution`. Il modello usa l'implementazione stock di CEBRA senza `trial_ids` e senza adapter trial-safe. Per ciascuna ancora, il sampler estrae un indice di differenza indipendente e uniforme tra tutti gli N elementi del buffer: i primi 10 sono vettori zero; gli altri sono `label[i] - label[i-10]`, anche ai confini tra trial. Somma la differenza alla label di riferimento e cerca il vicino piu prossimo nell'intero indice continuo. Anche le finestre neurali stock possono attraversare i confini interni dei trial. I conteggi effettivi per scope e condizione sono in `TABLE_STOCK_SAMPLER_POOL.csv`.

## Decoder di direzione

La balanced accuracy e misurata sul test held-out per Achilles. Il kNN e allenato sulle embedding train, k dispari da 1 a 99 e selezione su validation; il test viene valutato una sola volta. Le medie tra ratti non si applicano: qui c'e un ratto e un seed/split, quindi i valori sono descrittivi. Gli embedding full sono descrittivi e non hanno test held-out.

| Condizione | CEBRA stock | Soft CNN esistente | Soft Transformer esistente |
|---|---:|---:|---:|
""" + "\n".join(table_rows) + """

## Confronto Soft

Le colonne Soft usano i fit gia salvati nella cartella padre 2c. Non sono stati riaddestrati, modificati o sostituiti. Il controllo finale confronta gli hash salvati dal renderer con quelli correnti e con gli hash degli artefatti nei manifest dei fit. I file di confronto sono una nuova esportazione in questa cartella. Il confronto tra metodi non isola l'effetto del sampler: cambiano anche encoder e obiettivo. Serve come riferimento dei risultati esistenti, non come stima causale del solo campionamento.

Per gli embedding shuffled, i colori dei plot indicano la posizione/direzione reale. Anche il decoder valuta la direzione reale. Un valore sopra chance da solo non dimostra leakage.

## File principali

- `STOCK_SAMPLER_AUDIT.json`: implementazione e pool stock verificati.
- `TABLE_CEBRA_FITS.csv`, `TABLE_STOCK_SAMPLER_POOL.csv`, `TABLE_DIRECTION_DECODING.csv`.
- `TABLE_CEBRA_VS_SOFT_HELDOUT_TEST.csv`: confronto held-out con i fit Soft esistenti.
- `plots/`: embedding, loss e decoder CEBRA-only.
- `comparison_with_existing_soft/`: pannelli comparativi read-only.
- `FINAL_VERIFICATION.json` e `COMPARISON_INPUT_HASH_AUDIT.json`: hash e verifica degli output.
"""
    (ROOT / "AUDIT_CEBRA_STOCK.md").write_text(report, encoding="utf-8")

    index = ROOT / "PLOT_INDEX.md"
    current_index = index.read_text(encoding="utf-8")
    if "AUDIT_CEBRA_STOCK.md" not in current_index:
        additions = (
            "- `AUDIT_CEBRA_STOCK.md`: audit, protocollo stock, risultati held-out e nota sul confronto descrittivo.\n"
            "- `TABLE_CEBRA_VS_SOFT_HELDOUT_TEST.csv`: tabella pivot CEBRA vs fit Soft esistenti, senza refit Soft.\n"
        )
        index.write_text(current_index.rstrip() + "\n\n" + additions, encoding="utf-8")

    verification = read_json(ROOT / "FINAL_VERIFICATION.json")
    verification["audit_report_sha256"] = sha256(ROOT / "AUDIT_CEBRA_STOCK.md")
    verification["comparison_table_sha256"] = sha256(ROOT / "TABLE_CEBRA_VS_SOFT_HELDOUT_TEST.csv")
    verification["comparison_input_hash_audit_sha256"] = sha256(ROOT / "COMPARISON_INPUT_HASH_AUDIT.json")
    verification["soft_fit_refit"] = False
    verification["comparison_input_file_count_verified"] = audit["comparison_input_file_count_verified"]
    verification["soft_input_hashes_verified"] = audit["all_comparison_sources_match_recorded_hashes"]
    verification["soft_source_artifact_count_verified"] = audit["soft_source_artifact_count_verified"]
    verification["comparison_fit_manifest_artifact_hash_checks"] = audit["comparison_fit_manifest_artifact_hash_checks"]
    verification["comparison_output_hashes_verified"] = audit["comparison_output_hashes_verified"]
    verification["comparison_read_only"] = True
    verification["errors"] = []
    write_json(ROOT / "FINAL_VERIFICATION.json", verification)
    print(json.dumps({
        "status": "complete",
        "soft_fit_refit": False,
        "comparison_input_file_count_verified": audit["comparison_input_file_count_verified"],
        "soft_source_artifact_count_verified": audit["soft_source_artifact_count_verified"],
        "comparison_output_hashes_verified": audit["comparison_output_hashes_verified"],
        "summary_table": str(ROOT / "TABLE_CEBRA_VS_SOFT_HELDOUT_TEST.csv"),
        "audit": str(ROOT / "AUDIT_CEBRA_STOCK.md"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
