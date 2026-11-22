"""Measure frozen rat/monkey embeddings and their Soft target distributions."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits/2026-11-17/soft_spherical_geometry"
SEED = 20261117
inputs = {}


def load(path):
    path = ROOT / path if not Path(path).is_absolute() else Path(path)
    inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files if key != "neural"}


def geometry(z, *, hemisphere=False):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("Invalid embedding")
    norms = np.linalg.norm(z, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero embedding row")
    unit = z / norms[:, None]
    center = unit.mean(0)
    resultant = float(np.linalg.norm(center))
    dots = unit @ (center / max(resultant, 1e-12))
    angles = np.rad2deg(np.arccos(np.clip(dots, -1, 1)))
    covariance = np.cov(unit, rowvar=False)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0)
    weights = eigenvalues / max(eigenvalues.sum(), 1e-30)
    positive = weights[weights > 0]
    result = dict(n=len(z), native_dimension=z.shape[1], norm_min=float(norms.min()),
                  norm_max=float(norms.max()), resultant_length=resultant,
                  mean_pairwise_cosine=float((len(z) * resultant ** 2 - 1) / (len(z) - 1)),
                  cap95_radius_deg_about_mean=float(np.quantile(angles, .95)),
                  cap100_radius_deg_about_mean=float(angles.max()),
                  fraction_in_mean_centered_hemisphere=float(np.mean(dots >= 0)),
                  min_cosine_to_mean=float(dots.min()),
                  covariance_explained_ratios=weights.tolist(),
                  covariance_effective_rank=float(np.exp(-(positive * np.log(positive)).sum())))
    if hemisphere and z.shape[1] == 3:
        # Positive optimum proves all observed points lie in an open hemisphere.
        # The L-infinity bound affects the margin, not existence of a separator.
        constraints = np.column_stack((-unit, np.ones(len(unit))))
        fit = linprog([0, 0, 0, -1], A_ub=constraints, b_ub=np.zeros(len(unit)),
                      bounds=[(-1, 1)] * 3 + [(0, 1)], method="highs")
        if not fit.success:
            raise RuntimeError(f"Hemisphere feasibility failed: {fit.message}")
        axis = fit.x[:3]
        signed = float((unit @ (axis / max(np.linalg.norm(axis), 1e-12))).min())
        result.update(open_hemisphere_exists=bool(fit.x[3] > 1e-6 and signed > 1e-6),
                      separating_axis=axis.tolist(), min_signed_cosine_to_separating_axis=signed)
    return result


def target_probe(data, z, manifest, kind):
    config = manifest['config']
    specs, scales = config['metadata_specs'], manifest['scales']['scales']
    ids = np.random.default_rng(SEED).integers(len(z), size=512)
    batch = {}
    for spec in specs:
        key = spec['key']
        if key == 'behavior':
            if kind == 'rat': values = data['behavior']
            elif spec['geometry'] == 'euclidean': values = data['position_xy']
            elif config.get('target') == 'direction_ap': values = data['direction_active_passive'][:, None]
            else: values = data['direction'][:, None]
        else:
            # The monkey temporal objective uses concatenated recording time.
            values = data.get('recording_time_id', data.get(key))
        batch[key] = np.asarray(values)[ids].astype(np.float64)
    distance = np.zeros((512, 512), dtype=np.float64)
    total = sum(s.get('weight', 1.0) for s in specs)
    for spec, scale in zip(specs, scales):
        values = batch[spec['key']]
        if values.ndim == 1: values = values[:, None]
        delta = values[:, None, :] - values[None, :, :]
        if spec['geometry'] == 'categorical': component = np.any(delta != 0, axis=2).astype(float)
        elif spec['geometry'] == 'temporal': component = np.abs(delta[:, :, 0])
        else: component = np.linalg.norm(delta, axis=2)
        distance += spec.get('weight', 1.0) / total * component / scale['scale']
    np.fill_diagonal(distance, np.inf)
    x = np.asarray(z[ids], dtype=np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    logits = x @ x.T / config['embedding_temperature']
    np.fill_diagonal(logits, -np.inf)
    log_p = logits - logsumexp(logits, axis=1, keepdims=True)
    p = np.exp(log_p)
    results = []
    for tau in (config['metadata_temperature'], .1, .05):
        log_q = -distance / tau
        log_q -= logsumexp(log_q, axis=1, keepdims=True)
        q = np.exp(log_q)
        safe_q, safe_p = np.where(q > 0, log_q, 0), np.where(p > 0, log_p, 0)
        entropy = -(q * safe_q).sum(1)
        p_entropy = -(p * safe_p).sum(1)
        rows = dict(metadata_temperature=float(tau), current_training_setting=bool(tau == config['metadata_temperature']),
                    n_candidates=511, target_entropy=float(entropy.mean()),
                    target_effective_neighbors=float(np.exp(entropy).mean()),
                    target_effective_fraction=float(np.exp(entropy).mean() / 511),
                    target_top1_probability=float(q.max(axis=1).mean()),
                    prediction_effective_neighbors=float(np.exp(p_entropy).mean()),
                    kl_target_to_prediction=float((q * (safe_q - safe_p)).sum(1).mean()))
        labels = (np.argmax(data['behavior'][ids, 1:], axis=1) if kind == 'rat'
                  else data['direction'][ids])
        mismatch = labels[:, None] != labels[None, :]
        rows['target_mass_different_directions'] = float((q * mismatch).sum(1).mean())
        results.append(rows)
    return results


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"Refusing to replace previous audit: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    records, probes, supports = [], [], []
    for rat in ('achilles', 'buddy', 'cicero', 'gatsby'):
        common = None
        for condition in ('direction_position', 'time_direction_position'):
            for arch in ('cnn', 'transformer'):
                folder = Path('results/user_soft_rat_fullrecording_t1_3conditions_seed42_v1') / rat / condition / arch / 'seed_42'
                path = folder / 'embedding_full.npz'
                data = load(path); z = data['embedding_unit']; keep = data['valid_mask'].astype(bool)
                if common is None: common = data['source_id'][keep]
                record = dict(dataset='rat', experiment='full_recording', subject=rat, method='Soft '+arch,
                              condition=condition, seed=42, panel='1D/ED3', path=str(path), support='saved valid mask',
                              **geometry(z[keep], hemisphere=True))
                records.append(record)
                manifest = json.loads((ROOT / folder / 'manifest.json').read_text())
                for probe in target_probe(data, z, manifest, 'rat'):
                    probes.append(dict(dataset='rat', subject=rat, condition=condition, method='Soft '+arch, **probe))
        for condition in ('behavior', 'time'):
            path = Path('results/rat_paper_replication_2023_v1/ED3/cebra') / rat / condition / 'seed_42/embedding.npz'
            data = load(path); z = data['embedding']
            for matched in (False, True):
                keep = np.isin(data['source_id'], common) if matched else np.ones(len(z), bool)
                records.append(dict(dataset='rat', experiment='full_recording', subject=rat, method='CEBRA',
                    condition=condition, seed=42, panel='1D/ED3', path=str(path),
                    support='same valid source IDs as Soft' if matched else 'all saved CEBRA rows',
                    **geometry(z[keep], hemisphere=True)))
        print('RAT COMPLETE', rat, flush=True)

    specs = [
        ('b_time_active_4d', 'figure3b_active_time_4d', '3B Time', (0, 1)),
        ('active_direction', 'figure3b_e_active_target_4d', '3B/3E Direction active', (1, 2, 0)),
        ('c_position_active_3d', 'figure3c_active_position_3d', '3C Position active', (0, 1, 2)),
        ('d_time_active_3d', 'figure3d_active_time_3d', '3D Time active', (0, 1, 2)),
        ('e_direction_passive_4d', 'figure3e_passive_target_4d', '3E Direction passive', (1, 2, 0)),
        ('f_direction_ap_all_4d', 'figure3f_all_target_ap_4d', '3F Direction + A/P', (2, 0, 1)),
        ('g_position_all_4d', 'figure3g_all_position_only_4d_corrected', '3G Position all', (0, 1, 2)),
    ]
    for soft_name, cebra_name, panel, coords in specs:
        if soft_name == 'g_position_all_4d':
            base = Path('results/monkey_figure3_paper_v1/figure3g_position_only_correction_v1/stage02_embedding')
        else: base = Path('results/monkey_figure3_paper_v1/stage02_embedding')
        path = base / cebra_name / 'seed_42/all_trials.npz'
        reference = load(path)
        for arch in ('CEBRA', 'cnn', 'transformer'):
            if arch == 'CEBRA':
                data, actual_path, folder = reference, path, None
                z = data['embedding_raw']
            else:
                folder = ((Path('results/user_soft_monkey_figure3b_direction_4d_v1') / arch / 'seed_42') if soft_name == 'active_direction'
                    else Path('results/monkey_fig3_soft_descriptive_matched_v1') / soft_name / arch / 'seed_42')
                actual_path = folder / 'embedding.npz'; data = load(actual_path); z = data['embedding']
                manifest = json.loads((ROOT / folder / 'manifest.json').read_text())
                if soft_name == 'active_direction':
                    import joblib
                    source = ROOT / 'data/monkey_reaching_preload_smth_40/active_all.jl'
                    digest = hashlib.sha256(source.read_bytes()).hexdigest()
                    if digest != manifest['source_sha256']:
                        raise RuntimeError('Active direction source hash differs from fit')
                    inputs[str(source.relative_to(ROOT))] = digest
                    original = joblib.load(source)
                    data['position_xy'] = np.asarray(original['pos'], dtype=np.float32)
                    data['passive'] = np.repeat(np.asarray(original['passive']), 600)
                for key in ('time_id', 'direction', 'passive', 'position_xy'):
                    if not np.array_equal(data[key], reference[key]):
                        raise RuntimeError(f'Unmatched monkey support: {panel}/{arch}/{key}')
                soft_trials = np.unique(data['trial_id'], return_inverse=True)[1]
                reference_trials = np.unique(reference['trial_id'], return_inverse=True)[1]
                if not np.array_equal(soft_trials, reference_trials):
                    raise RuntimeError(f'Unmatched monkey trial order: {panel}/{arch}')
                supports.append(dict(panel=panel, architecture=arch, rows=len(z), same_trial_time_behavior=True,
                    exact_trial_id_labels=bool(np.array_equal(data['trial_id'], reference['trial_id'])),
                    id_mapping='trial ordinal order; exact time/direction/passive/position arrays match'))
                for probe in target_probe(data, z, manifest, 'monkey'):
                    probes.append(dict(dataset='monkey', subject='monkey', condition=soft_name, method='Soft '+arch, **probe))
            projected_norms = np.linalg.norm(z[:, coords], axis=1)
            record = dict(dataset='monkey', experiment='full_recording', subject='monkey',
                method=arch if arch == 'CEBRA' else 'Soft '+arch, condition=soft_name,
                seed=42, panel=panel, path=str(actual_path), support='all saved recording rows',
                plotted_coordinates_zero_based=coords,
                projected_norm_min=float(projected_norms.min()), projected_norm_max=float(projected_norms.max()),
                **geometry(z, hemisphere=True))
            records.append(record)
            if z.shape[1] == 4:
                curves = []
                sessions = data['passive'].reshape(-1, 600)[:, 0]
                direction = data['direction'].reshape(-1, 600)[:, 0]
                trials = z.reshape(-1, 600, 4)
                for session in np.unique(sessions):
                    for d in range(8):
                        group = trials[(sessions == session) & (direction == d)]
                        if not len(group): continue
                        mean = group.mean(axis=0)
                        if panel.startswith('3E') or soft_name == 'active_direction': mean /= max(np.linalg.norm(mean), 1e-12)
                        elif panel.startswith(('3F', '3G')): mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
                        curves.append(mean[:, coords])
                curve_norms = np.linalg.norm(np.concatenate(curves), axis=1)
                record['displayed_trial_mean_projection_norm_min'] = float(curve_norms.min())
                record['displayed_trial_mean_projection_norm_max'] = float(curve_norms.max())
        print('MONKEY COMPLETE', panel, flush=True)

    # Check whether the rat geometry depends on a single initialization.
    inventory = ROOT / 'results/stime_condivise_1e_ext4_2d/seed_extension_10seed/run_001/embedding_inventory.csv'
    with inventory.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['split'] != 'train' or row['fold'] != '0' or not row['method'].startswith(('CEBRA', 'Soft')): continue
            data = load(row['path']); z = data['embedding']
            records.append(dict(dataset='rat', experiment='1E_ED4_fold0_train_10seeds', subject=row['rat'],
                method=row['method'], condition=row['method'], seed=int(row['seed']), panel='1E/ED4',
                path=row['path'], support='all saved training rows', **geometry(z)))
    print('TEN-SEED RAT CHECK COMPLETE', flush=True)
    for name, rows in [('geometry', records), ('soft_targets', probes), ('monkey_support', supports)]:
        (OUT / (name+'.json')).write_text(json.dumps(rows, indent=2), encoding='utf-8')
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (OUT / (name+'.csv')).open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(list,tuple,dict)) else v for k,v in row.items()} for row in rows)
    manifest = dict(status='complete', created_utc=datetime.now(timezone.utc).isoformat(),
        fit_or_inference_performed=False, plots_generated=False, geometry_records=len(records),
        soft_probe_records=len(probes), diagnostic_seed=SEED, batch_size=512,
        caveats=['Cap radius is measured about the empirical mean direction, not an optimized minimal cap.',
                 'No uniform surface-coverage claim follows from small resultant length alone.',
                 '4D fits and projections/trial means are not measurements of a 3D unit sphere.',
                 'Temperature 0.1/0.05 probes are metadata-only counterfactuals; no model was retrained.',
                 'Observed association with broad targets is not a controlled training ablation.'],
        inputs_sha256=inputs, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k != 'inputs_sha256'}), flush=True)


if __name__ == '__main__': main()
