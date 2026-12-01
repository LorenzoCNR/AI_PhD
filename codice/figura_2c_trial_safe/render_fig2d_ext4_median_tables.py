"""Make copyable slide tables from the points plotted in Figure 2D and Ext4."""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .render_fig1e_ed4_2d_reduced import (
    CONSISTENCY_LABELS, LABELS, OUT, PANELS, RATS, SEEDS, STATS,
    decoding_points,
)


PERMUTATIONS = 99_999
OUTPUT = OUT.parent / "tabelle_presentazione/Tabelle_Figura_2D_Ext4.html"
EXT4_METRICS = ("train_cross_subject_r2", "train_run_r2")
RAT_NAMES = dict(zip(RATS, ("Achille", "Buddy", "Cicero", "Gatsby")))
EXT4_SOURCE = STATS / "ed4_plot_values_paper_aggregation.csv"
EXT4_BASELINE = (
    OUT.parent / "seed_extension_10seed/paper_statistics_10seed/run_001" / EXT4_SOURCE.name
)


def ext4_points() -> pd.DataFrame:
    columns = ["method", "rat", "metric", "seed", "peer", "value", "n_folds"]
    baseline = pd.read_csv(EXT4_BASELINE)
    points = pd.concat([
        baseline.loc[baseline["dataset"].eq("local"), columns],
        pd.read_csv(EXT4_SOURCE)[columns],
    ], ignore_index=True)
    points = points.loc[
        points["method"].isin(CONSISTENCY_LABELS) & points["metric"].isin(EXT4_METRICS)
    ].copy()
    if (points.duplicated(["method", "rat", "metric", "seed", "peer"]).any()
            or not points["n_folds"].eq(3).all()
            or not np.isfinite(points["value"]).all()):
        raise ValueError("Invalid Ext4 rows")
    return points


def friedman_permutation(values: np.ndarray, rng: np.random.Generator) -> float:
    """Use the Friedman rank statistic with Monte Carlo permutations within each seed."""
    ranks = rankdata(values, axis=1)
    centered = ranks - (values.shape[1] + 1) / 2
    observed = np.square(centered.sum(axis=0)).sum()
    exceedances = 0
    for start in range(0, PERMUTATIONS, 2_000):
        n = min(2_000, PERMUTATIONS - start)
        permuted = rng.permuted(np.broadcast_to(centered, (n, *centered.shape)), axis=2)
        scores = np.square(permuted.sum(axis=1)).sum(axis=1)
        exceedances += np.count_nonzero(scores >= observed - 1e-10)
    return (1 + exceedances) / (1 + PERMUTATIONS)


def holm(values: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    adjusted = {}
    previous = 0.
    for rank, (key, value) in enumerate(sorted(values.items(), key=lambda item: item[1])):
        previous = min(1., max(previous, value * (len(values) - rank)))
        adjusted[key] = previous
    return adjusted


def validate_and_score(points, methods, rat, metric, rng) -> float | None:
    subset = points.loc[points["rat"].eq(rat) & points["metric"].eq(metric)]
    expected_size = {
        "train_cross_subject_r2": 3, "train_run_r2": 9,
        "test_total_r2": 1, "test_position_error_cm": 1,
    }[metric]
    for method in methods:
        rows = subset.loc[subset["method"].eq(method)]
        if method == "PCA":
            expected = {"train_cross_subject_r2": 3, "train_run_r2": 0,
                        "test_total_r2": 1, "test_position_error_cm": 1}[metric]
            if len(rows) != expected:
                raise ValueError(f"Unexpected PCA coverage for {rat} / {metric}")
            continue
        counts = rows.groupby(rows["seed"].astype(int)).size()
        if counts.index.tolist() != list(SEEDS) or not counts.eq(expected_size).all():
            raise ValueError(f"Unexpected coverage for {rat} / {metric} / {method}")
        if metric == "train_cross_subject_r2" and set(rows["peer"]) != set(RATS) - {rat}:
            raise ValueError(f"Unexpected peer rats for {rat} / {method}")
        if metric == "train_run_r2":
            keys = set(zip(rows["seed"].astype(int), rows["peer"].astype(int)))
            if keys != {(seed, peer) for seed in SEEDS for peer in SEEDS if seed != peer}:
                raise ValueError(f"Unexpected run pairs for {rat} / {method}")
    if metric == "train_run_r2":
        return None
    subset = subset.loc[subset["method"].ne("PCA")].copy()
    subset["seed"] = subset["seed"].astype(int)
    blocks = subset.pivot_table(index="seed", columns="method", values="value", aggfunc="mean")
    if blocks.shape != (len(SEEDS), len(methods)-1) or not np.isfinite(blocks).all().all():
        raise ValueError(f"Incomplete paired blocks for {rat} / {metric}")
    return friedman_permutation(blocks.to_numpy(), rng)


def decimal(value: float, digits=1) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def p_text(value: float) -> str:
    return f"{value:.5f}".replace(".", ",")


def significance(value: float) -> str:
    if value < .001:
        return "***"
    if value < .01:
        return "**"
    if value < .05:
        return "*"
    return "ns"


def render_table(groups, raw, adjusted) -> str:
    methods = CONSISTENCY_LABELS | LABELS
    headers = []
    for method, label in methods.items():
        family, separator, condition = label.partition(" – ")
        header = escape(family)
        if separator:
            header += f'<span class="condition">{escape(condition)}</span>'
        style = ' class="soft"' if method.startswith("Soft ") else ""
        headers.append(f'<th scope="col"{style}>{header}</th>')

    summaries = [points.groupby(["rat", "metric", "method"])["value"].median()
                 for _, points, _, _, _ in groups]
    bodies = []
    for rat in RATS:
        rows = []
        for (panel, _, _, metrics, metric_labels), medians in zip(groups, summaries):
            for metric, label in zip(metrics, metric_labels):
                key = (rat, metric)
                values = [medians.get((*key, method), np.nan) for method in methods]
                scores = "".join(f'<td>{decimal(value) if np.isfinite(value) else "—"}</td>'
                                 for value in values)
                if key in adjusted:
                    p = adjusted[key]
                    p_cell = f'<td class="p" title="p grezzo = {p_text(raw[key])}">{p_text(p)}</td>'
                    sig_cell = f'<td class="sig"><strong>{significance(p)}</strong></td>'
                else:
                    p_cell = '<td class="p" title="Metrica descrittiva">—</td>'
                    sig_cell = '<td class="sig">—</td>'
                rows.append(f'<tr><td>{RAT_NAMES[rat]}</td><td>{panel}</td>'
                            f'<th scope="row">{escape(label)}</th>{scores}{p_cell}{sig_cell}</tr>')
        bodies.append(f'<tbody id="{rat}">\n' + '\n'.join(rows) + '\n</tbody>')

    header_cells = ''.join(headers)
    body_groups = '\n'.join(bodies)
    return f'''<div class="table-wrap" role="region" aria-label="Metriche e test per ratto" tabindex="0">
<table id="test-statistici"><thead><tr>
<th scope="col">Ratto</th><th scope="col">Figura</th><th scope="col">Metrica</th>
{header_cells}<th class="p" scope="col">p Holm</th><th class="sig" scope="col">Sig.</th>
</tr></thead>
{body_groups}
</table></div>'''


def main() -> None:
    decoding, consistency = decoding_points(), ext4_points()
    decoding_metrics = tuple(panel[0] for panel in PANELS)
    groups = [
        ("2D", decoding, LABELS, decoding_metrics,
         ("R² posizione + direzione (%) ↑", "Errore mediano posizione (cm) ↓")),
        ("Ext4", consistency, CONSISTENCY_LABELS, EXT4_METRICS,
         ("R² fra ratti (%) ↑", "R² fra run (%) ↑")),
    ]
    rng = np.random.default_rng(26_1126)
    raw = {}
    for _, points, labels, metrics, _ in groups:
        for rat in RATS:
            for metric in metrics:
                p = validate_and_score(points, labels, rat, metric, rng)
                if p is not None:
                    raw[rat, metric] = p
    adjusted = holm(raw)
    navigation = " · ".join(
        f'<a href="#{rat}">{RAT_NAMES[rat]}</a>' for rat in RATS
    )
    document = f"""<!doctype html>
<html lang="it">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Figura 2D ed Ext4 · Metriche e test fra metodi</title>
<style>
body {{font:16px Aptos,Arial,sans-serif; color:#19222b; max-width:1680px; margin:32px auto; padding:0 20px}}
.table-wrap {{overflow-x:auto; margin-top:14px}}
table {{width:100%; border-collapse:separate; border-spacing:0; font-size:14px; font-variant-numeric:tabular-nums}}
th,td {{padding:8px 7px; border-bottom:1px solid #d8dfe4; text-align:right}}
th:nth-child(-n+3),td:nth-child(-n+3) {{text-align:left}}
thead th {{background:#e5edf3; min-width:62px; vertical-align:bottom}}
thead th:nth-child(2) {{min-width:38px}}
thead th:nth-child(3) {{min-width:138px}}
tbody th {{font-weight:normal}}
tbody tr {{background:#fff}}
tbody tr:nth-child(even) {{background:#f4f7f9}}
tbody + tbody tr:first-child > * {{border-top:2px solid #c1cdd8}}
.soft {{color:#b62624}}
.condition {{display:block; font-size:12px; font-weight:normal}}
.p,.sig {{position:sticky; box-sizing:border-box; white-space:nowrap}}
.p {{right:3.5rem; width:5.5rem; min-width:5.5rem; border-left:1px solid #d8dfe4}}
.sig {{right:0; width:3.5rem; min-width:3.5rem}}
tbody .p,tbody .sig {{background:inherit}}
a {{color:#1c527b}}
@media print {{
  @page {{size:landscape}}
  body {{margin:0; padding:0}}
  nav {{display:none}}
  .table-wrap {{overflow:visible}}
  table {{font-size:9pt}}
  thead th,th,td,.p,.sig {{padding:4px; min-width:0}}
  thead th:nth-child(2),thead th:nth-child(3) {{min-width:0}}
  .condition {{font-size:8pt}}
  .p,.sig {{position:static; width:auto}}
}}
</style>
<h1>Figura 2D ed Ext4 · Metriche e test fra metodi</h1>
<nav aria-label="Vai al ratto">{navigation}</nav>
{render_table(groups, raw, adjusted)}
</html>
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".html.tmp")
    temporary.write_text(document, encoding="utf-8")
    temporary.replace(OUTPUT)
    for (rat, metric), p in adjusted.items():
        print(f"{rat:8} {metric:25} p={raw[rat, metric]:.5g} Holm={p:.5g}")
    print(OUTPUT)


if __name__ == "__main__":
    main()
