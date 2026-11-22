"""Soft-Time target, trial-safe sampling, and runner integration regressions."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from codice.figura_2c_trial_safe import run_time_soft, soft_trial_safe
from user_soft.loss import evaluate_soft, fit_distance_scales


def test_time_soft_gaussian_and_cross_trial_denominator():
    time = torch.tensor([62, 50, 60, 59, 60, 58, 61])
    trial = torch.tensor([4, 4, 9, 4, 4, 4, 4])
    generator = torch.Generator().manual_seed(42)
    z = torch.randn(7, 3, generator=generator, requires_grad=True)
    anchor = torch.tensor([1])
    result = evaluate_soft(z, {'time_id': time, 'trial_id': trial}, (), mode='time_soft',
                           anchor_indices=anchor, time_offset=10, time_sigma=2., temperature=1.)
    expected_weights = torch.tensor([np.exp(-.5), 0, 0, np.exp(-.125), 1.,
                                     np.exp(-.5), np.exp(-.125)], dtype=z.dtype)
    torch.testing.assert_close(result.Q[0], expected_weights / expected_weights.sum())
    assert time[result.Q[0].argmax()].item() == 60
    assert result.Q[0, 3] == result.Q[0, 6] > result.Q[0, 5]
    torch.testing.assert_close(result.Q.sum(1), torch.ones(1))
    assert result.Q[0, 1] == result.P[0, 1] == result.Q[0, 2] == 0
    assert result.P[0, 2] > 0
    unit = F.normalize(z, dim=1)
    logits = (unit[anchor] @ unit.T).masked_fill(~result.candidate_mask, -torch.inf)
    torch.testing.assert_close(result.P, logits.softmax(dim=1))
    torch.testing.assert_close(result.loss, -(result.Q[0, [0, 3, 4, 5, 6]]
                                              * logits.log_softmax(1)[0, [0, 3, 4, 5, 6]]).sum())
    result.loss.backward()
    assert not result.Q.requires_grad
    assert torch.isfinite(z.grad).all()
    assert z.grad[2].norm() > 0  # cross-trial negative affects the loss


def test_sampler_uses_times_guarantees_neighborhood_and_excludes_invalid_anchors():
    # The second trial contains timestamp 60, but it cannot be a positive for trial 5.
    times = torch.cat((torch.arange(45, 70), torch.arange(51, 61)))
    trial_ids = torch.tensor([5] * 25 + [14] * 10)
    sampler = run_time_soft.TimeSoftSampler(times, trial_ids)
    assert torch.equal(sampler.eligible, torch.arange(15))
    sampled = torch.Generator().manual_seed(42)
    candidates, anchors = sampler.sample(30, sampled)
    candidate_set = set(candidates.tolist())
    assert len(candidate_set) == len(candidates)
    assert set(trial_ids[candidates].tolist()) == {5, 14}
    for index in candidates[anchors]:
        required = torch.where((trial_ids == 5) & ((times - times[index] - 10).abs() <= 6))[0]
        assert set(required.tolist()) <= candidate_set
        assert trial_ids[index] == 5 and times[index] + 10 <= 69

    # A timestamp gap makes +10 unavailable despite having many later array rows.
    gap_times = torch.cat((torch.arange(45, 60), torch.arange(61, 75)))
    irregular = run_time_soft.TimeSoftSampler(gap_times, torch.full_like(gap_times, 5))
    assert 5 not in irregular.eligible  # anchor timestamp 50, missing timestamp 60
    with pytest.raises(ValueError, match='no training windows'):
        run_time_soft.TimeSoftSampler(torch.arange(10), torch.zeros(10, dtype=torch.long))


def test_configured_offset_sigma_and_missing_same_trial_positive():
    z = torch.eye(4)
    batch = dict(time_id=torch.tensor([50, 55, 56, 55]), trial_id=torch.tensor([2, 2, 2, 3]))
    anchor = torch.tensor([0])
    result = evaluate_soft(z, batch, (), mode='time_soft', anchor_indices=anchor,
                           time_offset=5, time_sigma=1.)
    torch.testing.assert_close(result.Q[0, 2] / result.Q[0, 1], torch.tensor(np.exp(-.5)).float())
    with pytest.raises(ValueError, match='exact offset'):
        evaluate_soft(z, {**batch, 'trial_id': torch.tensor([2, 3, 2, 3])}, (),
                      mode='time_soft', anchor_indices=anchor, time_offset=5)


def test_time_behavior_mixes_two_normalized_targets_with_one_softmax():
    z = torch.randn(5, 3, generator=torch.Generator().manual_seed(42), requires_grad=True)
    batch = dict(time_id=torch.tensor([50, 59, 60, 61, 60]), trial_id=torch.tensor([2, 2, 2, 2, 3]),
                 behavior=torch.tensor([[.1, 1, 0], [.2, 1, 0], [.3, 1, 0], [1., 0, 1], [.1, 1, 0]]))
    anchors = torch.tensor([0])
    specs = run_time_soft.BEHAVIOR_SPECS
    scales = fit_distance_scales(batch, specs, source_ids=range(len(z)))
    time = evaluate_soft(z, batch, (), mode='time_soft', temperature=1., anchor_indices=anchors)
    behavior = evaluate_soft(z, batch, specs, scales=scales, temperature=1., metadata_temperature=.5)
    mix = evaluate_soft(z, batch, specs, mode='time_behavior_soft', scales=scales,
                        temperature=1., metadata_temperature=.5, anchor_indices=anchors)
    torch.testing.assert_close(mix.Q, .5 * time.Q + .5 * behavior.Q[anchors])
    torch.testing.assert_close(mix.Q.sum(1), torch.ones(1))
    torch.testing.assert_close(mix.P, time.P)
    assert time.Q[0, 4] == 0 and mix.Q[0, 4] > 0 and mix.Q[0, 0] == mix.P[0, 0] == 0
    expected = -(mix.Q[0, 1:] * mix.P[0, 1:].log()).sum()
    torch.testing.assert_close(mix.loss, expected)
    mix.loss.backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize('overlap', ['source_id', 'trial_id'])
def test_split_loader_rejects_leakage_without_behavior(tmp_path, overlap):
    artifacts = {}
    for index, split in enumerate(run_time_soft.SPLITS):
        relative = f'data/split/achilles/{split}.npz'
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = dict(neural=np.zeros((12, 2), dtype=np.float32), time_id=np.arange(12),
                    source_id=np.arange(12) + 20 * index, trial_id=np.full(12, 5 + index))
        if split == 'valid':
            rows[overlap] -= 20 if overlap == 'source_id' else 1
        np.savez(path, **rows)
        artifacts[relative] = run_time_soft.sha256(path)
    (tmp_path / 'data/PREPARED.json').write_text(json.dumps(dict(artifacts=artifacts)), encoding='utf-8')
    with pytest.raises(ValueError, match=f'{overlap} overlap between train and valid'):
        run_time_soft.load_splits('achilles', tmp_path)


@pytest.mark.parametrize('architecture', ['cnn', 'transformer'])
def test_original_window_policy_and_checkpoint_resume(tmp_path, architecture):
    rng = np.random.default_rng(42)
    neural = rng.normal(size=(50, 4)).astype(np.float32)
    trial_ids = np.repeat([5, 42], 25)
    data = run_time_soft.prepare_windows(dict(neural=neural, trial_id=trial_ids,
                                              time_id=np.r_[100:125, 800:825], source_id=np.r_[0:25, 110:135]))
    original = soft_trial_safe.prepare_trials([dict(neural=x, position=np.ones(25))
                                               for x in np.split(neural, 2)], condition='Position')
    torch.testing.assert_close(data['windows'], original['windows'], rtol=0, atol=0)
    path = tmp_path / 'state.pt'
    options = dict(batch_size=8, seed=42, checkpoint_every=1, architecture=architecture, checkpoint_steps=(1,))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        initial = run_time_soft.fit(data, steps=1, checkpoint_path=path, **options)
        resumed = run_time_soft.fit(data, steps=3, checkpoint_path=path, **options)
        uninterrupted = run_time_soft.fit(data, steps=3, checkpoint_path=tmp_path / 'continuous' / 'state.pt', **options)
    finally:
        torch.set_num_threads(threads)
    assert initial[2] == resumed[2][:1] and resumed[2] == uninterrupted[2]
    assert soft_trial_safe._read_checkpoint(tmp_path / 'checkpoints' / 'step_00001.pt')['step'] == 1
    assert np.isfinite(resumed[2]).all()
    assert any(not torch.equal(a, b) for a, b in zip(initial[0].parameters(), resumed[0].parameters()))
    for name, param in resumed[0].state_dict().items():
        torch.testing.assert_close(param, uninterrupted[0].state_dict()[name], rtol=0, atol=0)
