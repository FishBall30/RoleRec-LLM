"""Independent ranking examples and compatibility with the frozen Day 2 baseline."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rolerec.data import Rating, load_movielens  # noqa: E402
from rolerec.evaluation import evaluate_popularity  # noqa: E402
from rolerec.retrieval import PopularityScorer, evaluate_retriever  # noqa: E402
from rolerec.split import Split, SplitConfig, build_split, load_config  # noqa: E402


def example():
    config = SplitConfig(train_end=10, val_end=20, seed=7, val_cold_count=1,
                         test_cold_count=1, ks=(1, 2, 3, 20))
    split = Split(
        train=(Rating("tr1", 1, 1, 5, 1), Rating("tr2", 2, 2, 4, 2),
               Rating("tr3", 3, 2, 5, 3), Rating("tr-low", 1, 3, 2, 4),
               Rating("tr-low-only", 7, 6, 1, 5)),
        val=(Rating("v1", 1, 2, 5, 10), Rating("v-seen", 1, 1, 4, 11),
             Rating("v-cold-new", 4, 4, 5, 12), Rating("v-low-only-user", 7, 2, 5, 13),
             Rating("v-low", 9, 6, 2, 14)),
        test=(Rating("t-cold", 1, 5, 5, 20), Rating("t-new", 4, 10, 4, 21)),
        val_cold_ids=(4,), test_cold_ids=(5,), excluded={},
    )
    return split, {item: None for item in (1, 2, 3, 4, 5, 6, 10)}, config


def read_predictions(output, phase):
    return [json.loads(line) for line in (output / f"predictions.{phase}.jsonl")
            .read_text(encoding="utf-8").splitlines()]


class TableScorer:
    model_name = "independent_hand_scores"

    def __init__(self):
        self.calls = []
        self.scores = {
            1: {1: 9.0, 2: 10.0, 3: 12.0, 4: 10.0, 5: 11.0, 6: 2.0, 10: 2.0},
            4: {4: 10.0, 10: 20.0},
        }

    def score(self, user_id, candidate_ids):
        # Its two-argument signature cannot receive the query's current target.
        if type(candidate_ids) is not tuple:
            raise AssertionError("candidate IDs must be immutable")
        self.calls.append((user_id, candidate_ids))
        return [self.scores.get(user_id, {}).get(item, 0.0) for item in candidate_ids]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="retrieval-contract-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.split, self.catalog, self.config = example()

    def evaluate(self, name="evaluation", *, scorer=None, split=None, catalog=None, config=None, **kwargs):
        output = self.directory / name
        summary = evaluate_retriever(
            self.split if split is None else split,
            self.catalog if catalog is None else catalog,
            self.config if config is None else config,
            TableScorer() if scorer is None else scorer, output, **kwargs,
        )
        return summary, output

    def test_popularity_adapter_matches_original_queries_and_summaries(self):
        synthetic = load_movielens(ROOT / "data/samples/synthetic-ml1m")
        config = load_config(ROOT / "configs/synthetic_day2.json")
        cases = [(self.split, self.catalog, self.config),
                 (build_split(synthetic, config), synthetic.movies, config)]
        for index, (split, catalog, config) in enumerate(cases):
            with self.subTest(case=index):
                old_path, new_path = self.directory / f"old-{index}", self.directory / f"new-{index}"
                old = evaluate_popularity(split, catalog, config, old_path)
                new = evaluate_retriever(split, catalog, config,
                                         PopularityScorer(split.train, config.positive_threshold), new_path)
                self.assertEqual(new["model"], old["model"])
                self.assertEqual(new["training"], old["training"])
                self.assertEqual(new["phases"], old["phases"])
                self.assertEqual(new, json.loads((new_path / "summary.json").read_text(encoding="utf-8")))
                for phase in ("val", "test"):
                    old_rows, new_rows = read_predictions(old_path, phase), read_predictions(new_path, phase)
                    self.assertEqual(len(new_rows), len(old_rows))
                    for before, after in zip(old_rows, new_rows):
                        self.assertEqual(after.pop("target_score"), float(before["target_popularity"]))
                        # Includes event/user IDs, rank, top-k, count, metrics and slices.
                        self.assertEqual(after, before)

    def test_personalized_ranks_ties_and_seen_target_restoration_match_hand_example(self):
        summary, output = self.evaluate()
        val = {row["event_id"]: row for row in read_predictions(output, "val")}
        self.assertEqual(val["v1"]["top_k"], [2, 4, 6, 10])
        self.assertEqual(val["v1"]["target_rank"], 1)
        self.assertEqual(val["v1"]["candidate_count"], 4)
        self.assertEqual(val["v-seen"]["top_k"], [2, 4, 1, 6, 10])
        self.assertEqual(val["v-seen"]["target_rank"], 3)
        self.assertEqual(val["v-seen"]["candidate_count"], 5)
        self.assertNotIn(3, val["v-seen"]["top_k"])  # Low-rating train history is filtered too.
        self.assertEqual(val["v-seen"]["metrics"]["recall@2"], 0)
        self.assertEqual(val["v-seen"]["metrics"]["ndcg@3"], 0.5)
        self.assertEqual(val["v-cold-new"]["top_k"], [10, 4, 1, 2, 3, 6])
        self.assertEqual(val["v-cold-new"]["target_rank"], 2)
        self.assertEqual(val["v-cold-new"]["item_slice"], "cold_item")
        self.assertEqual(val["v-cold-new"]["user_slice"], "new_user")
        metrics = summary["phases"]["val"]["slices"]["all"]["metrics"]
        self.assertEqual(metrics["recall@2"], 3 / 4)
        self.assertAlmostEqual(metrics["ndcg@2"], (1 + 2 / math.log2(3)) / 4)

    def test_low_rating_only_user_is_existing_and_low_heldout_rating_is_not_a_query(self):
        summary, output = self.evaluate()
        val = {row["event_id"]: row for row in read_predictions(output, "val")}
        row = val["v-low-only-user"]
        self.assertEqual(row["user_slice"], "existing_user")
        self.assertEqual(row["top_k"], [1, 2, 3, 4, 10])
        self.assertNotIn(6, row["top_k"])
        self.assertNotIn("v-low", val)
        phase = summary["phases"]["val"]
        self.assertEqual(phase["heldout_event_count"], 5)
        self.assertEqual(phase["query_count"], 4)
        self.assertEqual(phase["heldout_low_rating_count"], 1)
        self.assertEqual(phase["coverage"]["heldout_user_count"], 4)
        self.assertEqual(phase["coverage"]["evaluated_user_count"], 3)
        self.assertEqual(phase["coverage"]["evaluated_existing_user_count"], 2)
        self.assertEqual(phase["coverage"]["evaluated_new_user_count"], 1)

    def test_scorer_sees_each_user_once_per_phase_before_seen_filter_and_no_target(self):
        scorer = TableScorer()
        self.evaluate(scorer=scorer)
        validation_ids = (1, 2, 3, 4, 6, 10)
        test_ids = (1, 2, 3, 5, 6, 10)
        self.assertEqual(scorer.calls, [(1, validation_ids), (4, validation_ids), (7, validation_ids),
                                        (1, test_ids), (4, test_ids)])
        self.assertEqual(Counter(scorer.calls)[(1, validation_ids)], 1)
        self.assertIn(1, scorer.calls[0][1])  # Train-seen item is scored without target-dependent filtering.
        self.assertIn(3, scorer.calls[0][1])

    def test_validation_only_never_accesses_test_events(self):
        source = self.split

        class ValidationOnlySplit:
            train = source.train
            val = source.val
            val_cold_ids = source.val_cold_ids
            test_cold_ids = source.test_cold_ids

            @property
            def test(self):
                raise AssertionError("validation checkpoint selection accessed test labels")

        scorer = TableScorer()
        summary, output = self.evaluate(split=ValidationOnlySplit(), scorer=scorer, phases=("val",))
        self.assertEqual(set(summary["phases"]), {"val"})
        self.assertEqual(summary["evaluated_phases"], ["val"])
        self.assertFalse((output / "predictions.test.jsonl").exists())
        self.assertEqual(len(scorer.calls), 3)
        self.assertTrue(all(5 not in candidates for _, candidates in scorer.calls))

    def test_aggregate_only_keeps_metrics_but_writes_no_predictions(self):
        regular, _ = self.evaluate("with-predictions", phases=("val",))
        scorer = TableScorer()
        aggregate, output = self.evaluate("aggregate-only", scorer=scorer,
                                          phases=("val",), write_predictions=False)
        self.assertEqual(aggregate["phases"], regular["phases"])
        self.assertEqual(aggregate["training"], regular["training"])
        self.assertFalse(aggregate["predictions_written"])
        self.assertEqual({path.name for path in output.iterdir()}, {"summary.json"})
        self.assertEqual(len(scorer.calls), 3)

    def test_unselected_validation_events_are_not_accessed_in_test_only_mode(self):
        source = self.split

        class TestOnlySplit:
            train = source.train
            test = source.test
            val_cold_ids = source.val_cold_ids
            test_cold_ids = source.test_cold_ids

            @property
            def val(self):
                raise AssertionError("test-only evaluation accessed validation labels")

        summary, output = self.evaluate(split=TestOnlySplit(), phases=("test",))
        self.assertEqual(set(summary["phases"]), {"test"})
        self.assertFalse((output / "predictions.val.jsonl").exists())

    def test_empty_positive_phase_has_null_metrics_and_never_calls_scorer(self):
        split = replace(self.split, val=(Rating("v-all-low", 99, 10, 1, 10),), test=())

        class NoCalls:
            def score(self, user_id, candidate_ids):
                raise AssertionError("there are no eligible queries")

        summary, output = self.evaluate(split=split, scorer=NoCalls())
        for phase in ("val", "test"):
            self.assertEqual(read_predictions(output, phase), [])
            self.assertEqual(summary["phases"][phase]["query_count"], 0)
            self.assertEqual(summary["phases"][phase]["candidate_count"], {"min": None, "max": None})
            self.assertTrue(all(value is None for value in summary["phases"][phase]["slices"]["all"]["metrics"].values()))
            self.assertTrue(summary["phases"][phase]["excluded_reason"])

    def test_nonfinite_boolean_wrong_length_and_nonlist_scores_are_rejected(self):
        bad_factories = [
            lambda ids: [], lambda ids: [0.0] * (len(ids) + 1),
            lambda ids: tuple(0.0 for _ in ids), lambda ids: None,
            lambda ids: [float("nan")] * len(ids), lambda ids: [float("inf")] * len(ids),
            lambda ids: [float("-inf")] * len(ids), lambda ids: [True] * len(ids),
            lambda ids: ["1.0"] * len(ids), lambda ids: [10**400] * len(ids),
        ]
        for index, factory in enumerate(bad_factories):
            class BadScorer:
                def score(self, user_id, candidate_ids):
                    return factory(candidate_ids)

            with self.subTest(case=index), self.assertRaises(ValueError):
                self.evaluate(f"bad-scores-{index}", scorer=BadScorer())
            self.assertFalse((self.directory / f"bad-scores-{index}" / "summary.json").exists())

    def test_duplicate_catalog_or_cold_ids_are_rejected_before_scoring(self):
        for catalog in ([1, 2, 2, 3, 4, 5, 6, 10], [True, 2, 3, 4, 5, 6, 10]):
            scorer = TableScorer()
            with self.subTest(catalog=catalog), self.assertRaises(ValueError):
                self.evaluate(catalog=catalog, scorer=scorer)
            self.assertEqual(scorer.calls, [])
        for split in (replace(self.split, val_cold_ids=(4, 4)),
                      replace(self.split, test_cold_ids=(4,)),
                      replace(self.split, val_cold_ids=(99,))):
            with self.subTest(split=split), self.assertRaises(ValueError):
                self.evaluate(split=split)

    def test_duplicate_event_ids_and_train_leakage_are_rejected(self):
        invalid = [
            replace(self.split, train=self.split.train + (self.split.train[0],)),
            replace(self.split, train=self.split.train + (Rating("cold-leak", 1, 4, 5, 5),)),
            replace(self.split, train=self.split.train + (Rating("future-leak", 1, 10, 5, 10),)),
            replace(self.split, val=self.split.val + (self.split.val[0],)),
        ]
        for index, split in enumerate(invalid):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.evaluate(f"bad-events-{index}", split=split)
            self.assertFalse((self.directory / f"bad-events-{index}" / "summary.json").exists())

    def test_invalid_selected_phase_target_and_time_are_rejected(self):
        invalid_events = [Rating("bad", 1, 5, 5, 10), Rating("bad", 1, 99, 5, 10),
                          Rating("bad", 1, 2, 5, 9), Rating("bad", 1, 2, 5, 20)]
        for index, event in enumerate(invalid_events):
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.evaluate(f"bad-phase-{index}", split=replace(self.split, val=(event,)), phases=("val",))

    def test_options_reject_duplicate_phases_unknown_phases_and_boolean_coercion(self):
        for phases in ((), ("val", "val"), ("train",), "val", (True,)):
            with self.subTest(phases=phases), self.assertRaises(ValueError):
                self.evaluate(phases=phases)
        for value in (0, 1, "false", None):
            with self.subTest(write_predictions=value), self.assertRaises(ValueError):
                self.evaluate(write_predictions=value)

    def test_existing_output_is_never_overwritten(self):
        _, output = self.evaluate()
        before = {path.name: path.read_bytes() for path in output.iterdir()}
        scorer = TableScorer()
        with self.assertRaises(FileExistsError):
            self.evaluate(scorer=scorer)
        self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, before)
        self.assertEqual(scorer.calls, [])

    def test_input_permutation_does_not_change_results_and_inputs_are_not_mutated(self):
        before_split, before_catalog = deepcopy(self.split), deepcopy(self.catalog)
        first, first_path = self.evaluate("forward")
        shuffled = replace(self.split, train=tuple(reversed(self.split.train)),
                           val=tuple(reversed(self.split.val)), test=tuple(reversed(self.split.test)))
        second, second_path = self.evaluate("reverse", split=shuffled, catalog=list(reversed(self.catalog)))
        self.assertEqual(first, second)
        for phase in ("val", "test"):
            self.assertEqual(read_predictions(first_path, phase), read_predictions(second_path, phase))
        self.assertEqual(self.split, before_split)
        self.assertEqual(self.catalog, before_catalog)

    def test_future_frequency_cannot_change_frozen_popularity_or_existing_predictions(self):
        scorer = PopularityScorer(self.split.train, 4)
        first, first_path = self.evaluate("before-future", scorer=scorer)
        future = tuple(Rating(f"extra-{i}", 99, 10, 5, 22 + i) for i in range(5))
        second, second_path = self.evaluate("after-future", scorer=scorer,
                                           split=replace(self.split, test=self.split.test + future))
        self.assertEqual(first["training"], second["training"])
        self.assertEqual(read_predictions(first_path, "val"), read_predictions(second_path, "val"))
        original = {row["event_id"]: row for row in read_predictions(first_path, "test")}
        updated = {row["event_id"]: row for row in read_predictions(second_path, "test")}
        self.assertTrue(all(updated[event_id] == row for event_id, row in original.items()))
        self.assertEqual(scorer.score(99, (10,)), [0.0])

    def test_seen_target_below_requested_top_k_keeps_correct_rank(self):
        short = replace(self.config, ks=(1, 2))
        summary, output = self.evaluate(config=short)
        row = next(row for row in read_predictions(output, "val") if row["event_id"] == "v-seen")
        self.assertEqual(row["target_rank"], 3)
        self.assertEqual(row["top_k"], [2, 4])
        self.assertEqual(row["candidate_count"], 5)
        self.assertEqual(row["metrics"]["recall@2"], 0)
        self.assertEqual(summary["phases"]["val"]["slices"]["all"]["metrics"]["recall@2"], 0.75)

    def test_all_seen_catalog_still_restores_the_single_target(self):
        config = SplitConfig(train_end=10, val_end=20, val_cold_count=0, test_cold_count=0, ks=(1, 3))
        split = Split(train=(Rating("a", 1, 1, 5, 1), Rating("b", 1, 2, 1, 2)),
                      val=(Rating("c", 1, 2, 4, 10),), test=(), val_cold_ids=(), test_cold_ids=(), excluded={})
        _, output = self.evaluate(split=split, catalog=[1, 2], config=config)
        row = read_predictions(output, "val")[0]
        self.assertEqual(row["top_k"], [2])
        self.assertEqual(row["target_rank"], 1)
        self.assertEqual(row["candidate_count"], 1)
        self.assertEqual(row["metrics"]["ndcg@3"], 1)


class PopularityAdapterTests(unittest.TestCase):
    def test_counts_positive_events_not_users_and_preserves_unknown_zero_scores(self):
        events = [Rating("a", 1, 2, 5, 1), Rating("b", 1, 2, 4, 2), Rating("c", 2, 10, 3, 3)]
        scorer = PopularityScorer(events, 4)
        self.assertEqual(scorer.score(999, (2, 10, 99)), [2.0, 0.0, 0.0])
        events.clear()
        self.assertEqual(scorer.score(1, (2, 10)), [2.0, 0.0])
        scores = scorer.score(1, (2,))
        scores[0] = -100
        self.assertEqual(scorer.score(1, (2,)), [2.0])

    def test_bad_threshold_and_duplicate_ids_are_rejected(self):
        for threshold in (True, 0, 6, 4.0, "4"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                PopularityScorer([], threshold)
        event = Rating("same", 1, 1, 5, 1)
        with self.assertRaises(ValueError):
            PopularityScorer([event, event], 4)
        scorer = PopularityScorer([event], 4)
        with self.assertRaises(ValueError):
            scorer.score(1, (1, 1))
        with self.assertRaises(ValueError):
            scorer.score(True, (1,))


if __name__ == "__main__":
    unittest.main()
