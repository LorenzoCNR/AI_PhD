"""Score the two frozen fits in the approved Gaussian-logit comparison."""
from __future__ import annotations

import json
from statistics import mean

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, r2_score
import torch
import torch.nn.functional as F

from cebra_replica.rat_rebuild_1e_ed4_metrics_10seed import KS, decode
from user_soft.legacy_infonce import pairwise_cosine_logits
from user_soft.loss import evaluate_soft
from user_soft.rat_runner import atomic_json, parameter_hash, sha256
from user_soft.time_gaussian_logits_loss import evaluate_gaussian_logits, temporal_affinities

from . import run_achilles_gaussian_logits as experiment
from . import run_achilles_time_soft_2d as original
from . import run_time_soft as temporal
from . import soft_trial_safe as encoder


def mean_spearman(weights, similarities, mask):
    a = rankdata(np.where(mask, weights, np.nan), axis=1, nan_policy='omit')
    b = rankdata(np.where(mask, similarities, np.nan), axis=1, nan_policy='omit')
    a -= np.nanmean(a, axis=1, keepdims=True)
    b -= np.nanmean(b, axis=1, keepdims=True)
    scale = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    defined = scale > 0
    correlations = np.nansum(a[defined] * b[defined], axis=1) / scale[defined]
    return (float(correlations.mean()) if defined.any() else None), int(defined.sum())


def score_batch(z, data, indices, anchors):
    z = torch.as_tensor(z[indices], dtype=torch.float64)
    batch = {key: data[key][indices] for key in ('time_id', 'trial_id')}
    kwargs = dict(mode='time_soft', anchor_indices=anchors, scales=None, temperature=1.,
                  time_offset=10, time_sigma=2., metadata_temperature=.5,
                  allow_full_recording_scales=False)
    old = evaluate_soft(z, batch, (), **kwargs)
    new = evaluate_gaussian_logits(z, batch, (), **kwargs)
    torch.testing.assert_close(old.P, new.P, rtol=0., atol=0.)
    weights, support, own_trial, residual = temporal_affinities(
        *batch.values(), anchors, time_offset=10, time_sigma=2., dtype=z.dtype)
    central = own_trial & (residual == 0)
    assert torch.all(central.sum(1) == 1)
    local = own_trial & (residual.abs() <= 6)
    similarities = pairwise_cosine_logits(z, 1., anchor_indices=anchors)
    values = (weights.numpy(), similarities.numpy())
    full_rho, full_n = mean_spearman(*values, support.numpy())
    local_rho, local_n = mean_spearman(*values, local.numpy())
    scores = (similarities * central).sum(1, keepdim=True)
    # Exact ties receive their average rank. Exclude only the anchor from ranking.
    rank = 1 + (support & (similarities > scores)).sum(1)
    rank = rank.to(z.dtype) + .5 * ((support & (similarities == scores)).sum(1) - 1)
    result = dict(candidates=int(support.sum(1)[0]), anchors=len(anchors),
                  p_at_plus10=float((old.P * central).sum(1).mean()),
                  p_rank_plus10=float(rank.mean()), p_rank_plus10_median=float(rank.median()),
                  latent_spearman_all=full_rho, latent_spearman_all_defined=full_n,
                  latent_spearman_local=local_rho, latent_spearman_local_defined=local_n,
                  mean_local_candidates=float(local.sum(1).double().mean()))
    for label, item in (('original', old), ('new', new)):
        entropy = -torch.special.xlogy(item.Q, item.Q).sum(1).mean()
        result.update({
            f'h_q_{label}': float(entropy),
            f'ce_q_{label}': float(item.loss),
            f'kl_q_{label}': float(item.loss - entropy),
            f'q_{label}_at_plus10': float((item.Q * central).sum(1).mean()),
            f'q_{label}_outside_trial': float((item.Q * (support & ~own_trial)).sum(1).mean()),
        })
    return result


def read_embeddings(folder, splits):
    values = {}
    for role, partition in splits.items():
        with np.load(folder / f'{role}_embedding.npz', allow_pickle=False) as arrays:
            for name in temporal.ROW_FIELDS:
                np.testing.assert_array_equal(arrays[name], partition[name].numpy())
            values[role] = arrays['embedding_unit'].copy()
    return values


@torch.no_grad()
def decode_heldout(embedding, splits):
    data = [(embedding[role], splits[role]['behavior'].numpy()) for role in ('train', 'valid', 'test')]
    device = experiment.DEVICE
    k, valid_r2, joint, median_m = decode(*data, device=device)
    train_z = F.normalize(torch.as_tensor(data[0][0], device=device), dim=1)
    test_z = F.normalize(torch.as_tensor(data[2][0], device=device), dim=1)
    index = torch.cat([torch.topk(chunk @ train_z.T, max(KS), dim=1).indices.cpu()
                       for chunk in test_z.split(512)]).numpy()[:, :k]
    train_y, test_y = data[0][1], data[2][1]
    position = train_y[index, 0].mean(axis=1)
    direction = (train_y[:, 1:].argmax(1)[index].sum(axis=1) > k / 2).astype(int)
    return dict(selected_k=k, val_joint_r2=valid_r2, test_joint_r2=joint,
                test_position_r2=float(r2_score(test_y[:, 0], position)),
                test_error_cm=100 * median_m,
                test_direction_bacc=float(balanced_accuracy_score(test_y[:, 1:].argmax(1), direction)))


def checkpoint_interval(folder):
    marks = [folder / 'checkpoints' / f'step_{step:05d}.pt' for step in (500, 1000, 2000, 5000, 10000)]
    stamps = [path.stat().st_mtime for path in marks]
    if not all(a < b for a, b in zip(stamps, stamps[1:])):
        return None
    return stamps[-1] - stamps[0]


def main():
    torch.set_num_threads(2)
    out, ref = experiment.OUT, experiment.REFERENCE
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    evidence = json.loads((out / 'REFERENCE_VERIFICATION.json').read_text(encoding='utf-8'))
    for name, digest in manifest['artifacts'].items():
        assert sha256(out / name) == digest, name
    assert sha256(ref / 'decoding.json') == evidence['reference_manifest_sha256']
    splits = original.prepare_folds('achilles')[0][0]
    fit_original = read_embeddings(ref, splits)
    fit_new = read_embeddings(out, splits)
    torch.manual_seed(experiment.SEED)
    initial = encoder.make_model('cnn', 120, 3, experiment.DEVICE).eval()
    assert parameter_hash(initial) == evidence['reconstructed_initial_parameter_sha256']
    with torch.inference_mode():
        fit_initial = {role: torch.cat([encoder._encode(initial, chunk.to(experiment.DEVICE)).cpu()
                                       for chunk in data['windows'].split(512)]).numpy()
                       for role, data in splits.items() if role != 'test'}
    rows = []
    for role in ('train', 'valid'):
        data = splits[role]
        sampler = temporal.TimeSoftSampler(data['time_id'], data['trial_id'], 10, 2.)
        rng = torch.Generator(device='cpu').manual_seed(experiment.SEED)
        probes = [sampler.sample(512, rng) for _ in range(3)]
        for stage, embeddings in (('initial_shared', fit_initial), ('original_final', fit_original),
                                  ('new_final', fit_new)):
            for probe, (indices, anchors) in enumerate(probes):
                rows.append(dict(split=role, stage=stage, probe=probe,
                                 **score_batch(embeddings[role], data, indices, anchors)))
    scores = {name: decode_heldout(values, splits) for name, values in
              (('original', fit_original), ('new', fit_new))}
    old_score = original.read_completed_cell(ref)
    np.testing.assert_allclose(
        [scores['original'][key] for key in ('selected_k', 'val_joint_r2', 'test_joint_r2', 'test_error_cm')],
        [old_score['selected_k'], old_score['validation_total_r2'], old_score['test_total_r2'],
         old_score['test_position_error_m'] * 100], rtol=1e-6, atol=1e-6)
    grouped = []
    for role in ('train', 'valid'):
        for stage in ('initial_shared', 'original_final', 'new_final'):
            group = [row for row in rows if row['split'] == role and row['stage'] == stage]
            grouped.append(dict(split=role, stage=stage, **{
                key: (mean(usable) if (usable := [row[key] for row in group if row[key] is not None]) else None)
                for key in group[0] if key not in ('split', 'stage', 'probe')}))
    timing = dict(original_500_to_10000_s=checkpoint_interval(ref), new_500_to_10000_s=checkpoint_interval(out),
                  new_training_seconds=manifest['training_seconds_last_invocation'],
                  new_resumed_from_step=manifest['resumed_from_step'],
                  interval_definition='Wall-clock interval between saved step 500 and 10000 checkpoints')
    original.write_csv(out / 'METRICHE_BATCH.csv', rows)
    original.write_csv(out / 'CONFRONTO.csv', grouped)
    original.write_csv(out / 'DECODING_HELDOUT.csv', [dict(model=k, **v) for k, v in scores.items()])
    atomic_json(out / 'VALUTAZIONE.json', dict(scores=scores, timing=timing, grouped=grouped,
        probes='Three identical sampler draws per train or validation split, 512 anchors each',
        local_definition='Same trial, within six bins of offset +10',
        test_scope='Frozen preselected 10000-update encoders; k selected only on VALID'))
    print(json.dumps(dict(scores=scores, timing=timing), indent=2), flush=True)


if __name__ == '__main__':
    main()
