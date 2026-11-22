from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from user_soft import softclt_cebra_achilles_runner as runner
from user_soft import softclt_cebra_batches as batches


class AchillesHybridRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @staticmethod
    def training_data():
        trial_ids = torch.arange(2).repeat_interleave(40)
        time_ids = torch.arange(80)
        temporal = batches.temporal_choices(trial_ids, time_ids)
        neighbors = (1 - trial_ids[:, None]) * 40 + torch.arange(32)[None, :]
        windows = torch.randn(80, 10, 4, generator=torch.Generator().manual_seed(61))
        distance = torch.arange(32)[None, :].repeat(80, 1) / 32
        targets = {
            "time_only": torch.ones(80, 1),
            "time_neural": batches.positive_target(distance, None, beta=0),
        }
        return runner.TrainingData(windows, trial_ids, time_ids, temporal, neighbors, targets,
                                   {"source": "synthetic"})

    @staticmethod
    def make_model(_architecture, channels, output_dim, device):
        return nn.Sequential(nn.Flatten(), nn.Linear(10 * channels, 8), nn.GELU(),
                             nn.Dropout(0.2), nn.Linear(8, output_dim)).to(device)

    def test_six_cases_and_authentic_time_only(self):
        self.assertEqual(len(runner.CASE_SETTINGS), 6)
        time_config = runner.configuration("time_only", updates=1)
        time_config.update(batch_size=8, negative_count=12)
        train = self.training_data()
        with TemporaryDirectory() as folder, patch.object(runner.grid.trial_soft, "make_model", self.make_model):
            record = runner.fit_case(Path(folder), train, time_config, "cpu")
        self.assertEqual(time_config["rho"], 1)
        self.assertEqual(time_config["k"], 0)
        self.assertEqual(record["last"]["positive_columns"], 1)
        self.assertEqual(record["last"]["Q_entropy"], 0)
        self.assertEqual(record["last"]["KL_Q_P"], record["last"]["cross_entropy"])
        self.assertTrue(record["parameters_changed_this_run"])

    def test_overlap_counts_only_unmasked_pool_pairs(self):
        anchors = torch.tensor([0, 2])
        positives = torch.tensor([[3], [5]])
        negatives = torch.tensor([0, 1, 2, 3, 4, 5])
        trial_ids = torch.tensor([0, 0, 0, 0, 1, 0])
        time_ids = torch.tensor([10, 19, 21, 20, 11, 31])
        batch = batches.compose_shared_batch(anchors, positives, negatives, len(trial_ids))
        mask_before = batch.negative_mask.clone()
        metrics = runner.negative_overlap(batch, trial_ids, time_ids, 10)
        self.assertEqual(metrics, dict(overlapping_negative_pairs=3, valid_negative_pairs=8,
                                       anchors_with_overlapping_negative=2,
                                       distinct_overlapping_pool_windows=2, overlapping_fraction=3/8))
        torch.testing.assert_close(batch.negative_mask, mask_before)

    def test_checkpoint_restores_sampler_optimizer_and_dropout_rng(self):
        config = runner.configuration("time_neural", updates=3)
        config.update(batch_size=8, negative_count=12)
        train = self.training_data()
        with TemporaryDirectory() as folder, patch.object(runner.grid.trial_soft, "make_model", self.make_model):
            folder = Path(folder)
            first = runner.fit_case(folder / "resume", train, config, "cpu", stop_after=2)
            self.assertEqual(first["status"], "partial")
            torch.manual_seed(73)
            torch.rand(13)
            resumed = runner.fit_case(folder / "resume", train, config, "cpu")
            complete = runner.fit_case(folder / "control", train, config, "cpu")
            left = runner.checkpoint_at(folder / "resume/checkpoint.pt")
            right = runner.checkpoint_at(folder / "control/checkpoint.pt")
            self.assertEqual(resumed["resumed_from"], 2)
            self.assertEqual(resumed["new_optimizer_updates"], 1)
            self.assertEqual(resumed["status"], "complete")
            self.assertEqual(resumed["start_parameter_sha256"], first["parameter_sha256"])
            self.assertEqual(resumed["parameter_sha256"], complete["parameter_sha256"])
            self.assertTrue(resumed["parameters_changed_this_run"])
            self.assertEqual(left["history"], right["history"])
            for rng in ("sampler_rng", "torch_rng"):
                torch.testing.assert_close(left[rng], right[rng], rtol=0, atol=0)
            for key, value in right["optimizer"]["state"].items():
                for field, tensor in value.items():
                    torch.testing.assert_close(left["optimizer"]["state"][key][field], tensor, rtol=0, atol=0)
            for row in left["history"]:
                self.assertAlmostEqual(row["KL_Q_P"], row["cross_entropy"] - row["Q_entropy"])
                self.assertEqual(row["positive_columns"], 33)
            with self.assertRaisesRegex(RuntimeError, "Checkpoint settings"):
                runner.fit_case(folder / "resume", train, dict(config, embedding_temperature=1.0), "cpu")
            self.assertFalse((folder / "resume/RUNNING.lock").exists())


if __name__ == "__main__":
    unittest.main()
