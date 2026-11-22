"""Measure the cross-trial neural support and the effect of behavior on Q."""

from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import temperature_grid_achilles_runner as grid


OUTPUT = grid.OUTPUT.parent / "softclt_cebra" / "achilles" / "diagnostica_train"
NEIGHBOR_COUNTS = (8, 10, 16, 32, 64)
CALIBRATION_K = (16, 32)
NEURAL_TEMPERATURES = (0.05, 0.10, 0.20)
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
TIME_OFFSET = 10
TIE_TOLERANCE = 1e-7


def cross_trial_neighbors(profiles, trial_ids):
    """Return ordered neighbors, breaking equal cosines by original row order."""
    indices, similarities = [], []
    with threadpool_limits(limits=2, user_api="blas"):
        for start in range(0, len(profiles), 256):
            subset = slice(start, start + 256)
            cosine = profiles[subset] @ profiles.T
            cosine[trial_ids[subset, None] == trial_ids[None, :]] = -np.inf
            ordered = np.argsort(-cosine, axis=1, kind="stable")[:, :max(NEIGHBOR_COUNTS)]
            indices.append(ordered)
            similarities.append(np.take_along_axis(cosine, ordered, axis=1))
    cosine = np.concatenate(similarities)
    if not np.isfinite(cosine).all():
        raise ValueError("Not enough candidates from other trials")
    return np.concatenate(indices), cosine


def temporal_support(rows, indices, actual_centers):
    """Count signed temporal neighbors with disjoint actual input windows."""
    included = np.zeros(len(rows["source_id"]), dtype=bool)
    included[indices] = True
    eligible = np.zeros(len(included), dtype=np.int64)
    for offset in (-TIME_OFFSET, TIME_OFFSET):
        source = np.arange(max(0, -offset), min(len(included), len(included) - offset))
        candidate = source + offset
        valid = (
            included[source] & included[candidate]
            & (rows["trial_id"][source] == rows["trial_id"][candidate])
            & (rows["time_id"][candidate] - rows["time_id"][source] == offset)
            & (np.abs(actual_centers[candidate] - actual_centers[source]) >= TIME_OFFSET)
        )
        eligible[source[valid]] += 1
    return {str(n): int(np.count_nonzero(eligible[indices] == n)) for n in (0, 1, 2)}


def restrict_permutation(permutation, indices):
    """Delete excluded rows from permutation cycles, preserving a joint bijection."""
    included = np.zeros(len(permutation), dtype=bool)
    included[indices] = True
    donors = permutation[indices].copy()
    outside = ~included[donors]
    while outside.any():
        donors[outside] = permutation[donors[outside]]
        outside = ~included[donors]
    np.testing.assert_array_equal(np.sort(donors), indices)
    return donors


def report_neighborhood(support, cosine, neighbors, position, direction, trial_ids, k):
    selected = neighbors[:, :k]
    delta = np.abs(position[selected] - position[:, None])
    direction_agrees = direction[selected] == direction[:, None]
    same = direction_agrees.sum(axis=1)
    p10, p90 = np.quantile(position[selected], (0.1, 0.9), axis=1)
    return dict(
        support=support, windows=len(position), k=k,
        mixed_direction_pct=100 * np.mean((same > 0) & (same < k)),
        at_least_two_each_direction_pct=100 * np.mean((same >= 2) & (same <= k - 2)),
        position_p90_minus_p10_m_median=np.median(p90 - p10),
        position_mean_absolute_gap_m=delta.mean(),
        same_direction_pair_pct=100 * direction_agrees.mean(),
        kth_neighbor_cosine_median=np.median(cosine[:, k - 1]),
        kth_neighbor_cosine_p10=np.quantile(cosine[:, k - 1], 0.1),
        median_distinct_neighbor_trials=np.median([len(np.unique(trial_ids[row])) for row in selected]),
    )


def ranking_thresholds(neural_distance, behavior_distance):
    """Find beta*tau_N thresholds for strict reversals among neurally untied pairs."""
    k = neural_distance.shape[1]
    first, second = np.triu_indices(k, k=1)
    neural_gap = neural_distance[:, second] - neural_distance[:, first]
    behavior_gain = behavior_distance[:, first] - behavior_distance[:, second]
    eligible = neural_gap > TIE_TOLERANCE
    can_reverse = eligible & (behavior_gain > TIE_TOLERANCE)
    thresholds = neural_gap[can_reverse] / behavior_gain[can_reverse]
    return np.sort(thresholds), int(eligible.sum())


def report_beta(support, k, cosine, neighbors, position, direction, shuffled, position_scale):
    near = neighbors[:, :k]
    neural_distance = (1.0 - cosine[:, :k]).astype(np.float64)
    actual_position_gap = np.abs(position[near] - position[:, None])
    actual_direction_agrees = direction[near] == direction[:, None]
    eligible_best = neural_distance <= neural_distance[:, :1] + TIE_TOLERANCE
    anchor_rows = np.arange(len(near))
    for condition, p, d in (("real", position, direction), ("shuffle", *shuffled)):
        position_gap = np.abs(p[near] - p[:, None])
        direction_agrees = d[near] == d[:, None]
        behavior_distance = 0.5 * (position_gap / position_scale + (~direction_agrees))
        thresholds, pairs = ranking_thresholds(neural_distance, behavior_distance)
        if pairs == 0:
            raise ValueError("No neurally untied candidate pairs")
        for tau in NEURAL_TEMPERATURES:
            base_logits = -neural_distance / tau
            log_q0 = base_logits - logsumexp(base_logits, axis=1, keepdims=True)
            q0 = np.exp(log_q0)
            for beta in BETAS:
                logits = base_logits - beta * behavior_distance
                log_q = logits - logsumexp(logits, axis=1, keepdims=True)
                q = np.exp(log_q)
                if not np.allclose(q.sum(axis=1), 1) or not np.isfinite(q).all():
                    raise ValueError("Invalid Q")
                best = logits.argmax(axis=1)
                kl = (q * (log_q - log_q0)).sum(axis=1)
                yield dict(
                    support=support, windows=len(near), k=k, behavior=condition, neural_tau=tau, beta=beta,
                    top1_changed_pct=100 * np.mean(best != 0),
                    top1_strictly_worse_neural_pct=100 * np.mean(~eligible_best[anchor_rows, best]),
                    top1_neural_tie_anchor_pct=100 * np.mean(eligible_best.sum(axis=1) > 1),
                    pair_rank_reversals_pct=100 * np.searchsorted(thresholds, beta * tau, side="left") / pairs,
                    untied_neural_pairs=pairs,
                    kl_qbeta_to_q0_mean=kl.mean(), kl_qbeta_to_q0_p90=np.quantile(kl, 0.9),
                    total_variation_mean=(0.5 * np.abs(q - q0).sum(axis=1)).mean(),
                    effective_neighbors_mean=np.exp(-(q * log_q).sum(axis=1)).mean(),
                    q_weighted_real_position_gap_m=(q * actual_position_gap).sum(axis=1).mean(),
                    q_weighted_real_same_direction_pct=100 * (q * actual_direction_agrees).sum(axis=1).mean(),
                    q_weighted_assigned_position_gap_m=(q * position_gap).sum(axis=1).mean(),
                    q_weighted_assigned_same_direction_pct=100 * (q * direction_agrees).sum(axis=1).mean(),
                )


def main():
    train = grid.read_subject("achilles", ("train",))["train"]
    trial_ids = train["trial_id"]
    starts = np.r_[0, np.flatnonzero(np.diff(trial_ids) != 0) + 1]
    stops = np.r_[starts[1:], len(trial_ids)]
    disjoint = np.concatenate([np.arange(start + 5, stop - 4, TIME_OFFSET) for start, stop in zip(starts, stops)])
    actual_centers = np.concatenate([np.arange(start, stop).clip(start + 5, stop - 5)
                                     for start, stop in zip(starts, stops)])
    np.testing.assert_array_equal(train["valid_mask"], np.arange(len(trial_ids)) == actual_centers)
    supports = {
        "disjoint_250ms": disjoint, "strict_trial_interior": np.flatnonzero(train["valid_mask"]),
        "all_train_windows": np.arange(len(trial_ids)),
    }
    profiles = train["prepared"]["windows"].numpy().mean(axis=1)
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Cosine requires nonzero neural profiles")
    profiles /= norms
    position, direction = train["position"].ravel(), train["direction"]
    position_scale = float(np.ptp(position))
    if position_scale <= 0:
        raise ValueError("Position needs a nonzero scale")
    perm_path = grid.OUTPUT / "achilles/shared/position_direction_TRAIN_PERMUTATION.npz"
    with np.load(perm_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["recipient_source_id"], train["source_id"])
        permutation = archive["permutation"]
    np.testing.assert_array_equal(np.sort(permutation), np.arange(len(trial_ids)))

    neighborhood_rows, beta_rows, support_info, shuffle_info = [], [], {}, {}
    for support, indices in supports.items():
        trials = trial_ids[indices]
        neighbors, cosine = cross_trial_neighbors(profiles[indices], trials)
        if not np.all(trials[neighbors] != trials[:, None]):
            raise ValueError("Cross-trial neighbor condition violated")
        p, d = position[indices], direction[indices]
        support_info[support] = dict(
            windows=len(indices), trials=len(np.unique(trials)),
            distinct_input_start_rows=len(np.unique(actual_centers[indices])),
            temporal_positive_count_per_anchor=temporal_support(train, indices, actual_centers),
        )
        for k in NEIGHBOR_COUNTS:
            neighborhood_rows.append(report_neighborhood(support, cosine, neighbors, p, d, trials, k))
        if support != "disjoint_250ms":
            donors = restrict_permutation(permutation, indices)
            shuffle_info[support] = dict(
                mapping_hash=grid.config_hash(donors.tolist()),
                donors_changed_from_original_mapping=int(np.count_nonzero(donors != permutation[indices])),
            )
            for k in CALIBRATION_K:
                beta_rows.extend(report_beta(support, k, cosine, neighbors, p, d,
                                           (position[donors], direction[donors]), position_scale))
        print(support, support_info[support], flush=True)
    grid.write_csv(OUTPUT / "VICINATI_TRAIN.csv", neighborhood_rows)
    grid.write_csv(OUTPUT / "EFFETTO_BETA_SU_Q.csv", beta_rows)
    grid.atomic_json(OUTPUT / "PROVENIENZA.json", dict(
        train_input=train["provenance"], label_shuffle=dict(
            path=str(perm_path), sha256=grid.sha256(perm_path), mappings_by_support=shuffle_info,
            policy="existing joint TRAIN permutation; exclude edge rows from permutation cycles for strict support",
        ),
        supports=support_info, k=list(NEIGHBOR_COUNTS), calibration_k=list(CALIBRATION_K),
        neural_tau=list(NEURAL_TEMPERATURES), beta=list(BETAS),
        neural_distance="1-cosine on uncentered mean rates over all 10 bins; different trials",
        behavior_distance="0.5 * (absolute position gap / TRAIN range + direction mismatch)",
        train_position_range_m=position_scale, tie_tolerance=TIE_TOLERANCE,
        target="row softmax(-D_N/tau_N - beta*D_B) on fixed k nearest other-trial windows",
        temporal_offset_bins=TIME_OFFSET,
        temporal_support_policy="same trial, exact nominal lag, disjoint effective window supports",
        trained_models=0, python=sys.executable, script_sha256=grid.sha256(Path(__file__)),
    ))


if __name__ == "__main__":
    main()
