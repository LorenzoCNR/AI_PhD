import unittest

import torch
from torch.nn import functional as F

from user_soft.softclt_cebra_batches import (
    compose_shared_batch,
    draw_shared_batch,
    evaluate_hybrid_soft,
    positive_target,
    temporal_choices,
)


class SharedNegativeSamplerTest(unittest.TestCase):
    def test_temporal_offsets_stop_at_trial_edges(self):
        trials = torch.arange(2).repeat_interleave(22)
        times = torch.arange(44)
        choices = temporal_choices(trials, times)
        self.assertEqual(choices[16].tolist(), [6, -1])
        self.assertEqual(choices[26].tolist(), [-1, 36])
        self.assertEqual(choices[10].tolist(), [0, 20])
        for anchor, candidate in enumerate(choices.tolist()):
            for index in candidate:
                if index >= 0:
                    self.assertEqual(trials[anchor], trials[index])
                    self.assertEqual(abs(int(times[index] - times[anchor])), 10)

    def test_shared_pool_deterministic_and_forward_indices_unique(self):
        trials = torch.arange(2).repeat_interleave(40)
        times = torch.arange(80)
        temporal = temporal_choices(trials, times)
        other_trial = (1 - trials[:, None]) * 40
        neighbors = other_trial + torch.arange(32)[None, :]

        def draw():
            return draw_shared_batch(temporal, neighbors, torch.Generator().manual_seed(42),
                                     batch_size=64, negative_count=24)

        batch, replay = draw(), draw()
        for field in batch.__dataclass_fields__:
            torch.testing.assert_close(getattr(batch, field), getattr(replay, field), rtol=0, atol=0)
        torch.testing.assert_close(batch.positives[:, 1:], neighbors[batch.anchors])
        self.assertEqual(batch.positives.shape, (64, 33))
        self.assertEqual(batch.negative_mask.shape, (64, 24))
        self.assertEqual(len(torch.unique(batch.encode_indices)), len(batch.encode_indices))
        torch.testing.assert_close(batch.encode_indices[batch.anchor_offsets], batch.anchors)
        torch.testing.assert_close(batch.encode_indices[batch.positive_offsets], batch.positives)
        torch.testing.assert_close(batch.encode_indices[batch.negative_offsets], batch.negatives)

    def test_collisions_are_row_local_and_soft_loss_matches_reference(self):
        anchors = torch.tensor([0, 1])
        positives = torch.tensor([[2, 3], [4, 2]])
        negatives = torch.tensor([0, 1, 2, 3, 5])
        batch = compose_shared_batch(anchors, positives, negatives, 6)
        self.assertEqual(batch.negative_mask.tolist(),
                         [[False, True, False, False, True], [True, False, False, True, True]])
        z = torch.randn(6, 3, generator=torch.Generator().manual_seed(9)).requires_grad_()
        Q_pos = torch.full((2, 2), 0.5)
        result = evaluate_hybrid_soft(z, batch, Q_pos)
        torch.testing.assert_close(result.Q.sum(1), torch.ones(2))
        torch.testing.assert_close(result.P.sum(1), torch.ones(2))
        self.assertTrue(torch.all(result.P[:, 2:][~batch.negative_mask] == 0))
        self.assertTrue(torch.all(result.P[:, 2:][batch.negative_mask] > 0))
        self.assertTrue(torch.all(result.Q[:, 2:] == 0))
        normalized = F.normalize(z, dim=1)
        expected = []
        for i, anchor in enumerate(anchors):
            candidate = torch.cat((positives[i], negatives[batch.negative_mask[i]]))
            self.assertEqual(len(torch.unique(candidate)), len(candidate))
            self.assertNotIn(anchor.item(), candidate.tolist())
            logits = normalized[candidate] @ normalized[anchor] / 0.5
            target = F.pad(Q_pos[i], (0, len(candidate) - len(Q_pos[i])))
            expected.append(F.cross_entropy(logits[None], target[None]))
        torch.testing.assert_close(result.loss, torch.stack(expected).mean())
        result.loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad[5].abs().sum().item(), 0)

    def test_beta_zero_and_behavior_weights_keep_same_support(self):
        D_N = torch.tensor([[0.1, 0.2], [0.15, 0.19]])
        D_B = torch.tensor([[0.75, 0.15], [0.15, 0.75]])
        shuffled = D_B.flip(1)
        Q_0 = positive_target(D_N, None, beta=0)
        torch.testing.assert_close(Q_0, positive_target(D_N, shuffled, beta=0), rtol=0, atol=0)
        for beta in (0.5, 1):
            Q = positive_target(D_N, D_B, beta=beta)
            torch.testing.assert_close(Q.sum(1), torch.ones(2))
            torch.testing.assert_close(Q[:, 0], torch.full((2,), 0.5))
            torch.testing.assert_close(Q[:, 1:], 0.5 * F.softmax(-D_N / 0.1 - beta * D_B, dim=1))
            self.assertFalse(torch.equal(Q, positive_target(D_N, shuffled, beta=beta)))


if __name__ == "__main__":
    unittest.main()
