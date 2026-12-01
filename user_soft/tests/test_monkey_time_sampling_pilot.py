import unittest

import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch

from codice.figura_2c_trial_safe.run_monkey_time_sampling_pilot import temporal_weights
from codice.figura_2c_trial_safe.score_monkey_time_sampling_pilot import (
    as_unit, fit_decoders, predictions, metrics)
from user_soft.monkey_downstream import KNN_NEIGHBORS, _knn_predict


class TestSamplingPilot(unittest.TestCase):
    def test_gapped_union_trial_and_self_mask(self):
        times = torch.tensor([1, 10, 11, 12, 29, 1, 11])
        trials = torch.tensor([80] * 5 + [3] * 2)
        anchors = torch.tensor([0, 5, 0])
        support, valid, q = temporal_weights(times, trials, anchors)
        for row, anchor in enumerate(anchors):
            candidates = support[row, valid[row]]
            self.assertTrue(torch.all(trials[candidates] == trials[anchor]))
            self.assertTrue(torch.all(candidates != anchor))
        torch.testing.assert_close(q[0, 1], q[0, 3])
        self.assertEqual(support[0, q[0].argmax()].item(), 2)
        torch.testing.assert_close(q[0], q[2])
        torch.testing.assert_close(q.sum(1), torch.ones(3))
        self.assertEqual(int(torch.count_nonzero(q[1])), 1)

    def test_decoder_reproduces_reference_cosine_votes_and_xy(self):
        rng = np.random.default_rng(42)
        train = as_unit(rng.normal(size=(100, 4)))
        train_xy = rng.normal(size=(100, 2))
        train_dir = rng.integers(0, 8, size=100)
        valid = as_unit(rng.normal(size=(25, 4)))
        valid_xy = rng.normal(size=(25, 2))
        decoders = fit_decoders(train, train_xy, valid, valid_xy)
        ridge, knn_xy, direction = predictions(decoders, valid, train_xy, train_dir)
        ref = NearestNeighbors(n_neighbors=KNN_NEIGHBORS, metric='cosine', algorithm='brute').fit(train)
        ref_xy, ref_dir = _knn_predict(ref, valid, train_xy, train_dir)
        np.testing.assert_allclose(knn_xy, ref_xy)
        np.testing.assert_array_equal(direction, ref_dir)
        matched = metrics(knn_xy, direction, ridge, knn_xy, direction)
        self.assertEqual(matched['knn36_position_xy_r2'], 1)
        self.assertEqual(matched['knn36_direction_accuracy'], 1)
        self.assertEqual(matched['knn36_median_euclidean_position_error_cm'], 0)


if __name__ == '__main__':
    unittest.main()
