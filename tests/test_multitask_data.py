import itertools
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rolerec.data import Rating
from rolerec.multitask_data import derive_targets


class MultiTargetTests(unittest.TestCase):
    def test_strict_later_boundary_and_censoring(self):
        events = [Rating(str(i), 1, i + 1, 4 if i % 2 else 2, t)
                  for i, t in enumerate((10, 10, 20, 21, 90))]
        rows, audit = derive_targets(events, observation_end=100, horizon=10)
        self.assertEqual([r.returned for r in rows], [1, 1, 1, 0, None])
        self.assertEqual(audit["right_censored"], 1)
        self.assertEqual(audit["return_positive"], 3)

    def test_small_exhaustive_oracle_and_permutation(self):
        for times in itertools.product(range(4), repeat=3):
            events = [Rating(str(i), 1 + i % 2, i + 1, 3 + i % 2, t)
                      for i, t in enumerate(times)]
            rows, audit = derive_targets(events, observation_end=5, horizon=2)
            expected = {e.event_id: (None if e.timestamp + 2 >= 5 else int(any(
                o.user_id == e.user_id and e.timestamp < o.timestamp <= e.timestamp + 2
                for o in events))) for e in events}
            self.assertEqual({r.event.event_id: r.returned for r in rows}, expected)
            reverse, other = derive_targets(events[::-1], observation_end=5, horizon=2)
            self.assertEqual(rows, reverse)
            self.assertEqual(audit, other)

    def test_stage_boundary_is_not_filled_from_future(self):
        rows, _ = derive_targets([Rating("a", 1, 1, 5, 97)], observation_end=100, horizon=4)
        self.assertIsNone(rows[0].returned)
        with self.assertRaises(ValueError):
            derive_targets([Rating("a", 1, 1, 5, 100)], observation_end=100)

    def test_invalid_or_duplicate(self):
        event = Rating("a", 1, 1, 5, 1)
        for horizon in (True, 0, -1):
            with self.assertRaises(ValueError):
                derive_targets([event], observation_end=100, horizon=horizon)
        with self.assertRaises(ValueError):
            derive_targets([event, event], observation_end=100)
        rows, audit = derive_targets([], observation_end=100)
        self.assertEqual(rows, ())
        self.assertEqual(audit["events"], 0)


if __name__ == "__main__":
    unittest.main()
