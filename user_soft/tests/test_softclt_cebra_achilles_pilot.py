import unittest

import torch
from torch.nn import functional as F

from user_soft import softclt_cebra_achilles_pilot as pilot
from user_soft import softclt_cebra_batches as batches
from user_soft import softclt_cebra_weighted_runner as weighted


class PilotBehaviorSamplingTest(unittest.TestCase):
    def test_mixed_query_uses_within_trial_donors_and_excludes_anchor(self):
        trial = torch.tensor([0, 0, 0, 1, 1, 1])
        time = torch.arange(0, 60, 10)
        position = torch.tensor([0., 1., 2., 3., 4., 5.])
        direction = torch.tensor([0, 0, 1, 0, 1, 1])
        temporal = batches.temporal_choices(trial, time)
        sampler = pilot.TrialSafeMixedSampler(position, direction, temporal, torch.device("cpu"))
        self.assertEqual(sampler.donors.tolist(), [0, 1, 3, 4])
        torch.testing.assert_close(sampler.time_difference.ravel(), torch.ones(4))
        anchors = torch.arange(len(trial))
        positive = sampler.sample(anchors, torch.Generator().manual_seed(5))
        self.assertTrue(torch.all(anchors != positive))
        torch.testing.assert_close(direction[anchors], direction[positive])
        distance = (position[:, None] - (position + 1)[None, :]).abs()
        distance.masked_fill_(direction[:, None] != direction[None, :], torch.inf)
        distance.fill_diagonal_(torch.inf)
        torch.testing.assert_close(positive, distance.argmin(dim=0))
        self.assertNotEqual(trial[1], trial[positive[1]])

    def test_behavior_collision_adds_mass_and_never_duplicates_denominator(self):
        anchors = torch.tensor([0, 1, 2])
        positives = torch.tensor([[1, 2], [2, 3], [3, 0]])
        shared = torch.tensor([0, 1, 2, 3, 4])
        extra = torch.tensor([1, 3, 4])
        base_Q = torch.full((3, 2), 0.25)
        batch, Q, added = pilot.make_behavior_batch(anchors, positives, shared, extra, 5, base_Q)
        self.assertEqual(added.tolist(), [False, False, True])
        torch.testing.assert_close(Q, torch.tensor([[.75, .25, 0], [.25, .75, 0], [.25, .25, .5]]))
        z = torch.randn(len(batch.encode_indices), 3).requires_grad_()
        result = pilot.hybrid_loss(z, batch, Q, added, 0.5)
        torch.testing.assert_close(result.Q.sum(1), torch.ones(3))
        torch.testing.assert_close(result.P.sum(1), torch.ones(3))
        self.assertTrue((result.P[:2, 2] == 0).all())
        self.assertTrue((result.P[:, 3:][~batch.negative_mask] == 0).all())
        self.assertTrue((result.Q[:, 3:] == 0).all())
        expected = []
        embedding = F.normalize(z, dim=1)
        for i, anchor in enumerate(anchors):
            indices = torch.cat((positives[i], extra[i:i+1][added[i:i+1]], shared[batch.negative_mask[i]]))
            self.assertEqual(len(indices), len(indices.unique()))
            self.assertNotIn(int(anchor), indices.tolist())
            Q_row = Q[i, :2 + int(added[i])]
            padded = F.pad(Q_row, (0, len(indices) - len(Q_row)))
            logits = 2 * embedding[indices] @ embedding[anchor]
            expected.append(F.cross_entropy(logits[None], padded[None]))
        torch.testing.assert_close(result.loss, torch.stack(expected).mean())
        result.loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_reference_stream_is_independent_of_k_and_behavior(self):
        trial = torch.arange(2).repeat_interleave(80)
        temporal = batches.temporal_choices(trial, torch.arange(160))
        nearest = (1 - trial[:, None]) * 80 + torch.arange(64)[None, :]
        sequences = []
        for k in pilot.KS:
            reference = torch.Generator().manual_seed(42)
            behavior = torch.Generator().manual_seed(10042)
            sequence = []
            for _ in range(3):
                anchors, positives = batches.draw_anchors_and_positives(temporal, nearest[:, :k], reference, 32)
                shared = torch.randperm(len(trial), generator=reference)[:64]
                torch.randint(10, (32,), generator=behavior)
                sequence.append(pilot.previous.tensor_hash(anchors, positives[:, 0], shared))
            sequences.append(sequence)
        self.assertTrue(all(s == sequences[0] for s in sequences))
        self.assertEqual(len(pilot.CONDITIONS), 4)
        self.assertEqual(pilot.configuration(32, "time_only")["k"], 0)
        self.assertEqual(pilot.configuration(32, "time_only")["target_weights"], [1, 0, 0])
        self.assertEqual(pilot.configuration(32, "hybrid_real")["max_updates"], 10000)

    def test_independent_masses_exclude_disabled_positive_columns(self):
        anchors = torch.tensor([0])
        sequence = torch.tensor([[1, 2, 3]])
        pool = torch.tensor([0, 1, 2, 4])
        D_N = torch.tensor([[0.1, 0.4]])
        for weights, behavior, expected in (
            ((0.0, 0.3, 0.7), torch.tensor([4]), ([2, 3, 4], [False, True, False, False])),
            ((0.25, 0.0, 0.75), torch.tensor([1]), ([1, 1], [False, False, True, True])),
            ((0.25, 0.75, 0.0), torch.tensor([5]), ([1, 2, 3], [False, False, False, True])),
            ((0.0, 0.0, 1.0), torch.tensor([4]), ([4], [False, True, True, False])),
        ):
            base = weighted.base_positive_weights(D_N, weights)
            batch, Q, separate = weighted.weighted_batch(anchors, sequence, pool, behavior, base, weights, 6)
            self.assertEqual(batch.positives[0].tolist(), expected[0])
            self.assertEqual(batch.negative_mask[0].tolist(), expected[1])
            torch.testing.assert_close(Q.sum(1), torch.ones(1))
            if weights == (0.25, 0.0, 0.75):
                self.assertEqual(separate.tolist(), [False])
                torch.testing.assert_close(Q, torch.tensor([[1.0, 0.0]]))
        with self.assertRaisesRegex(ValueError, "sum to one"):
            weighted.check_weights((0.4, 0.4, 0.4))


if __name__ == "__main__":
    unittest.main()
