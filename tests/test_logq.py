import itertools
import math
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rolerec.logq import inclusion_probability, LogQContentTrainer
from rolerec.data import Rating
from rolerec.two_tower import TrainConfig


class LogQTests(unittest.TestCase):
    def test_exhaustive_marginal(self):
        for n in range(1, 9):
            for count in range(1, n + 1):
                for size in range(1, n + 1):
                    batches = list(itertools.combinations(range(n), size))
                    expected = sum(any(i < count for i in batch) for batch in batches) / len(batches)
                    self.assertAlmostEqual(inclusion_probability(n, count, size), expected)

    def test_bounds(self):
        for args in [(True, 1, 1), (2, 3, 1), (3, 1, 4), (0, 1, 1)]:
            with self.assertRaises(ValueError):
                inclusion_probability(*args)

    def test_real_update_and_zero_negative_skip(self):
        features = {1: [1., 0.], 2: [0., 1.]}
        events = [Rating("a", 1, 1, 5, 1), Rating("b", 2, 2, 5, 2)]
        model = LogQContentTrainer(events, 4, TrainConfig(dim=2, hidden_dim=4, batch_size=2, epochs=1), features, {})
        before = model.parameter_hash()
        stats = model.train_epoch()
        self.assertEqual(stats["updates"], 1)
        self.assertNotEqual(model.parameter_hash(), before)
        self.assertTrue(math.isfinite(stats["loss"]))
        one = LogQContentTrainer(events[:1], 4, model.config, features, {})
        before = one.parameter_hash()
        self.assertEqual(one.train_epoch()["skipped_batches"], 1)
        self.assertEqual(one.parameter_hash(), before)
