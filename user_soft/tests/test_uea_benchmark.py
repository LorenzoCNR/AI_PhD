from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from user_soft import uea_benchmark as benchmark
from user_soft.uea_data import InteriorWindows, fit_standardization, split_train


def make_dataset():
    values = np.random.default_rng(42).standard_normal((12, 31, 4), dtype=np.float32)
    train_ids, valid_ids = split_train(len(values))
    center, scale, _ = fit_standardization(values[train_ids])
    values = (values - center) / scale
    y = np.array(['a', 'b'] * 6)
    return SimpleNamespace(dataset='synthetic', archive_sha256='fixture', device=torch.device('cpu'),
                           train_ids=train_ids, valid_ids=valid_ids,
                           train=InteriorWindows(values[train_ids], train_ids, 'cpu'),
                           valid=InteriorWindows(values[valid_ids], valid_ids, 'cpu'),
                           train_y=y[train_ids], valid_y=y[valid_ids])


def protocol():
    return dict(updates=3, interval=1, dim=16, anchors=16, delta=10, sigma=2.,
                temperature=1., pool='complete_candidate_union')


def test_window_mapping_overlap_and_split():
    train, valid = split_train(20)
    assert not np.intersect1d(train, valid).size
    np.testing.assert_array_equal(np.sort(np.r_[train, valid]), np.arange(20))
    values = np.arange(2*21*2, dtype=np.float32).reshape(2, 21, 2)
    dataset = InteriorWindows(values, [7, 11], 'cpu')
    candidates = torch.tensor([0, 11, 12, 23])
    expected = values[[0, 0, 1, 1]][:, :10].copy()
    expected[1::2] = values[:, -10:]
    np.testing.assert_array_equal(dataset.windows(candidates), expected)
    assert dataset.sources[candidates].tolist() == [7*21+5, 7*21+16, 11*21+5, 11*21+16]
    fitted_mean, _, _ = fit_standardization(values[:1])
    np.testing.assert_array_equal(fitted_mean, values[0].mean(axis=0))


@pytest.mark.parametrize('arch', benchmark.ARCHITECTURES)
def test_matched_objectives_and_gradients(arch):
    data = make_dataset().train
    config = protocol()
    sampler = benchmark.sampler_for(data, config)
    batch = sampler.sample(config['anchors'], torch.Generator().manual_seed(7))
    torch.manual_seed(7)
    model = benchmark.make_model(arch, data.channels, config['dim'], 'cpu').eval()
    hard_model = copy.deepcopy(model)
    soft, reference, candidates, anchors, metadata = benchmark.objective(model, data, batch, config)
    rng = torch.Generator().manual_seed(8)
    hard, matched, _, _, _ = benchmark.objective(hard_model, data, batch, config, rng)
    torch.testing.assert_close(reference.P, matched.P)
    torch.testing.assert_close(reference.Q, matched.Q)
    torch.testing.assert_close(reference.Q.sum(1), torch.ones(len(anchors)))
    torch.testing.assert_close(reference.P.sum(1), torch.ones(len(anchors)))
    row = torch.arange(len(anchors))
    assert torch.all(reference.P[row, anchors] == 0)
    across_trials = metadata['trial_id'][anchors, None] != metadata['trial_id'][None, :]
    assert across_trials.any() and torch.all(reference.Q[across_trials] == 0)
    assert torch.all(reference.P[across_trials] > 0)
    selected = torch.multinomial(reference.Q, 1, generator=torch.Generator().manual_seed(8))
    torch.testing.assert_close(hard, -reference.P.gather(1, selected).log().mean())
    for loss, network in ((soft, model), (hard, hard_model)):
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in network.parameters())
        assert any(p.grad.norm() > 0 for p in network.parameters())
    pooled, windows, _ = benchmark.encode(model, data, keep_windows=True)
    assert windows.shape == (len(data), config['dim'])
    np.testing.assert_allclose(np.linalg.norm(windows, axis=1), 1., atol=1e-6)
    np.testing.assert_array_equal(pooled, windows.reshape(len(data.trial_ids), 22, 16).max(1))
    assert len(candidates) <= len(data)


def test_hard_resume_preserves_update_sequence(tmp_path, monkeypatch):
    dataset = make_dataset()
    save = benchmark._save_checkpoint

    def interrupt_at_one(path, state):
        save(path, state)
        if state['step'] == 1:
            raise RuntimeError('interrupted after checkpoint')

    monkeypatch.setattr(benchmark, '_save_checkpoint', interrupt_at_one)
    with pytest.raises(RuntimeError, match='interrupted'):
        benchmark.train_job(dataset, 'transformer', 'hard', 42, protocol(), tmp_path, 'resume', pilot=False)
    monkeypatch.setattr(benchmark, '_save_checkpoint', save)
    for tag in ('resume', 'uninterrupted'):
        benchmark.train_job(dataset, 'transformer', 'hard', 42, protocol(), tmp_path, tag, pilot=False)
    records = [benchmark._read_checkpoint(tmp_path / 'fits' / tag / 'synthetic/transformer/hard/seed_42/checkpoint.pt')
               for tag in ('resume', 'uninterrupted')]
    assert records[0]['losses'] == records[1]['losses']
    for name in records[0]['model']:
        torch.testing.assert_close(records[0]['model'][name], records[1]['model'][name], atol=0, rtol=0)
