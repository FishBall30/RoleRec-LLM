"""Independent pair-count oracles and label-blind observed-rating evaluation."""
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rolerec.data import Rating
from rolerec.ranking_metrics import binary_auc, binary_logloss, group_auc, evaluate_observed
from rolerec.split import Split, SplitConfig


def fixture():
    train = (Rating("train-low", 10, 1, 2, 1), Rating("train-positive", 20, 2, 5, 2))
    val = (Rating("v1", 10, 1, 1, 10), Rating("v2", 10, 2, 4, 11),
           Rating("v3", 20, 4, 5, 12), Rating("v4", 20, 6, 2, 13),
           Rating("v5", 30, 4, 5, 14), Rating("v6", 40, 6, 1, 15))
    test = (Rating("t1", 30, 5, 1, 20), Rating("t2", 30, 2, 4, 21))
    return Split(train, val, test, (4,), (5,), {}), tuple(range(1, 7)), SplitConfig(
        train_end=10, val_end=20, positive_threshold=4, val_cold_count=1, test_cold_count=1)


class FixedScorer:
    model_name = "synthetic_fixed_logits"
    def __init__(self):
        self.calls = []
        self.scores = {(10, 1): 0.0, (10, 2): 1.0, (20, 4): 0.0, (20, 6): 1.0,
                       (30, 4): 2.0, (40, 6): -1.0, (30, 5): 1.0, (30, 2): 1.0}

    def score_pairs(self, user_ids, item_ids):
        self.calls.append((tuple(user_ids), tuple(item_ids)))
        return [self.scores[(u, i)] for u, i in zip(user_ids, item_ids)]


class BinaryMetricsTests(unittest.TestCase):
    def test_auc_hand_pairs_and_ties(self):
        self.assertEqual(0.875, binary_auc([1, 1, 0, 0], [3, 2, 2, 1]))
        self.assertEqual(0.5, binary_auc([1, 0, 1, 0], [0, 0, 0, 0]))
        self.assertEqual(0.0, binary_auc([1, 0], [-2, 2]))
        self.assertEqual(1.0, binary_auc([1, 0], [2, -2]))

    def test_auc_matches_independent_positive_negative_pair_oracle(self):
        rng = random.Random(20261211)
        for size in range(2, 35):
            labels = [rng.randrange(2) for _ in range(size)]
            scores = [rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0]) for _ in labels]
            pairs = [(scores[p], scores[n]) for p in range(size) if labels[p] == 1
                     for n in range(size) if labels[n] == 0]
            expected = (sum(1 if pos > neg else 0.5 if pos == neg else 0 for pos, neg in pairs) / len(pairs)
                        if pairs else None)
            self.assertEqual(expected, binary_auc(labels, scores))

    def test_logloss_hand_probability_and_extreme_finite_logits(self):
        self.assertAlmostEqual(math.log(2), binary_logloss([0, 1], [0, 0]))
        self.assertAlmostEqual(-math.log(0.8), binary_logloss([1, 0], [math.log(4), -math.log(4)]))
        self.assertEqual(1000.0, binary_logloss([0, 1], [1000, -1000]))
        self.assertEqual(0.0, binary_logloss([1, 0], [1000, -1000]))
        self.assertEqual(1e308, binary_logloss([0, 0], [1e308, 1e308]))

    def test_gauc_uses_eligible_user_event_weights_not_pairs_or_all_users(self):
        result = group_auc([1, 1, 2, 2, 2, 2, 3, 3, 3],
                           [1, 0, 1, 1, 0, 0, 1, 1, 1], [1, 0, 0, 0, 1, 1, 99, 99, 99])
        # User 1: AUC 1 over 2 events; user 2: AUC 0 over 4. User 3 excluded.
        self.assertAlmostEqual(1 / 3, result["value"])
        self.assertEqual(2, result["eligible_users"])
        self.assertEqual(6, result["eligible_events"])
        self.assertEqual(1, result["excluded_single_class_users"])
        self.assertEqual(3, result["excluded_single_class_events"])
        self.assertAlmostEqual(2 / 3, result["event_coverage"])

    def test_empty_single_class_and_globally_mixed_single_class_users(self):
        self.assertIsNone(binary_auc([], []))
        self.assertIsNone(binary_logloss([], []))
        self.assertIsNone(binary_auc([1, 1], [1, 2]))
        self.assertIsNotNone(binary_logloss([1, 1], [1, 2]))
        self.assertIsNone(group_auc([1, 2], [1, 0], [2, 0])["value"])
        self.assertEqual(0, group_auc([1, 2], [1, 0], [2, 0])["event_coverage"])
        self.assertIsNone(group_auc([], [], [])["event_coverage"])

    def test_invalid_metric_inputs_are_rejected(self):
        for labels, scores in (([1], []), ([True], [0]), ([2], [0]), ([1], [True]),
                               ([0], [float("nan")]), ([0], [float("inf")]), ([1], [10**1000])):
            with self.subTest(labels=labels, scores_type=type(scores[0]).__name__ if scores else "empty"):
                for function in (binary_auc, binary_logloss):
                    with self.assertRaises(ValueError):
                        function(labels, scores)
        with self.assertRaises(ValueError):
            group_auc([True], [1], [0])


class ObservedEvaluationTests(unittest.TestCase):
    def test_all_observed_events_and_old_cold_user_slice_definitions(self):
        split, catalog, config = fixture()
        scorer = FixedScorer()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "observed"
            summary = evaluate_observed(split, catalog, config, scorer, output)
            self.assertEqual(summary, json.loads((output / "summary.json").read_text(encoding="utf-8")))
            predictions = [json.loads(line) for line in (output / "predictions.val.jsonl").read_text(encoding="utf-8").splitlines()]
        all_slice = summary["phases"]["val"]["slices"]["all"]
        self.assertEqual((6, 3, 3), (all_slice["count"], all_slice["pos"], all_slice["neg"]))
        self.assertAlmostEqual(7 / 9, all_slice["metrics"]["auc"])
        self.assertEqual(0.5, all_slice["metrics"]["gauc"])
        self.assertAlmostEqual(2 / 3, all_slice["gauc_coverage"]["event_coverage"])
        slices = summary["phases"]["val"]["slices"]
        self.assertEqual(4, slices["existing_user"]["count"])  # A low-only train user is existing.
        self.assertEqual(2, slices["new_user"]["count"])
        self.assertEqual(2, slices["cold_item"]["count"])
        self.assertIsNone(slices["cold_item"]["metrics"]["auc"])
        self.assertIsNone(slices["cold_item"]["metrics"]["gauc"])
        self.assertIsNotNone(slices["cold_item"]["metrics"]["logloss"])
        self.assertEqual(1, slices["cold_item/new_user"]["count"])
        self.assertEqual(3, slices["warm_item/existing_user"]["count"])
        self.assertEqual("existing_user", predictions[0]["user_slice"])
        self.assertEqual(1, predictions[0]["item_id"])  # Train-seen observed pair remains evaluated.
        self.assertEqual("warm_item", next(p for p in predictions if p["event_id"] == "v4")["item_slice"])
        self.assertEqual(0.5, summary["phases"]["test"]["slices"]["all"]["metrics"]["auc"])

    def test_validation_only_cannot_read_test_and_passes_only_ids(self):
        original, catalog, config = fixture()
        class GuardedSplit:
            train, val = original.train, original.val
            val_cold_ids, test_cold_ids = original.val_cold_ids, original.test_cold_ids
            @property
            def test(self):
                raise AssertionError("validation selection read test labels")
        scorer = FixedScorer()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "val-only"
            summary = evaluate_observed(GuardedSplit(), catalog, config, scorer, output, phases=("val",), write_predictions=False)
            self.assertEqual(["summary.json"], [p.name for p in output.iterdir()])
        self.assertEqual(["val"], summary["evaluated_phases"])
        self.assertEqual([((10, 10, 20, 20, 30, 40), (1, 2, 4, 6, 4, 6))], scorer.calls)
        self.assertNotIn('"user_id":', json.dumps(summary))
        self.assertNotIn('"event_id":', json.dumps(summary))

    def test_label_changes_do_not_change_scorer_requests_or_logits(self):
        split, catalog, config = fixture()
        changed = replace(split, val=tuple(replace(e, rating=6 - e.rating) for e in split.val))
        scorers = [FixedScorer(), FixedScorer()]
        with tempfile.TemporaryDirectory() as temporary:
            first = evaluate_observed(split, catalog, config, scorers[0], Path(temporary) / "a", phases=("val",))
            second = evaluate_observed(changed, catalog, config, scorers[1], Path(temporary) / "b", phases=("val",))
        self.assertEqual(scorers[0].calls, scorers[1].calls)
        self.assertAlmostEqual(1 - first["phases"]["val"]["slices"]["all"]["metrics"]["auc"],
                               second["phases"]["val"]["slices"]["all"]["metrics"]["auc"])

    def test_event_order_invariance_and_empty_phase(self):
        split, catalog, config = fixture()
        reverse = replace(split, train=tuple(reversed(split.train)), val=tuple(reversed(split.val)))
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary) / "a", Path(temporary) / "b"
            self.assertEqual(evaluate_observed(split, catalog, config, FixedScorer(), a, phases=("val",)),
                             evaluate_observed(reverse, catalog, config, FixedScorer(), b, phases=("val",)))
            self.assertEqual((a / "predictions.val.jsonl").read_bytes(), (b / "predictions.val.jsonl").read_bytes())
            empty = evaluate_observed(replace(split, val=()), catalog, config, FixedScorer(), Path(temporary) / "empty", phases=("val",))
            for slice in empty["phases"]["val"]["slices"].values():
                self.assertEqual({"auc": None, "gauc": None, "logloss": None}, slice["metrics"])

    def test_bad_scorer_outputs_fail_without_success_summary(self):
        split, catalog, config = fixture()
        for result in (None, (), [0.0], [True] * 6, [float("nan")] * 6, [float("inf")] * 6):
            class BadScorer:
                def score_pairs(self, user_ids, item_ids):
                    return result
            with self.subTest(result_type=type(result).__name__), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / "failed"
                with self.assertRaises(ValueError):
                    evaluate_observed(split, catalog, config, BadScorer(), output, phases=("val",))
                self.assertFalse((output / "summary.json").exists())

    def test_duplicates_time_catalog_and_cold_leakage_are_rejected(self):
        split, catalog, config = fixture()
        bad_splits = [replace(split, val=split.val + (split.val[0],)),
                      replace(split, val=(replace(split.val[0], event_id="train-low"),)),
                      replace(split, val=(replace(split.val[0], timestamp=9),)),
                      replace(split, val=(replace(split.val[0], item_id=5),)),
                      replace(split, val=(replace(split.val[0], item_id=9999),)),
                      replace(split, train=(replace(split.train[0], item_id=4),))]
        for bad in bad_splits:
            with tempfile.TemporaryDirectory() as temporary, self.assertRaises(ValueError):
                evaluate_observed(bad, catalog, config, FixedScorer(), Path(temporary) / "bad", phases=("val",))

    def test_output_cannot_be_overwritten_and_invalid_phases_rejected(self):
        split, catalog, config = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileExistsError):
                evaluate_observed(split, catalog, config, FixedScorer(), temporary)
            for phases in ((), ("train",), ("val", "val"), (True,)):
                with self.assertRaises(ValueError):
                    evaluate_observed(split, catalog, config, FixedScorer(), Path(temporary) / "unused", phases=phases)


if __name__ == "__main__":
    unittest.main()
