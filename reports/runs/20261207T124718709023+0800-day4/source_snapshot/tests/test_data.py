"""Independent, hand-checkable tests for parsing and temporal item holdout.

Fixtures in this module are synthetic; they are not MovieLens observations and
their checks do not measure recommendation quality on a real dataset.
"""

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rolerec.data import Dataset, Movie, Rating, load_movielens  # noqa: E402
from rolerec.split import (  # noqa: E402
    SplitConfig,
    build_split,
    load_config,
    select_cold_items,
)


class MovieLensParsingTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)
        self.write_files(
            movies="1::Café (1999)::Drama|Comedy\n2::Second (2000)::Action\n",
            ratings="2::1::5::0\n1::2::3::100\n",
        )

    def write_files(self, *, movies=None, ratings=None):
        if movies is not None:
            (self.directory / "movies.dat").write_bytes(movies.encode("latin-1"))
        if ratings is not None:
            (self.directory / "ratings.dat").write_bytes(ratings.encode("ascii"))

    def assert_error_at_line(self, filename, line_number):
        with self.assertRaises(ValueError) as context:
            load_movielens(self.directory)
        message = str(context.exception)
        self.assertRegex(message, rf"(?i)(?:{filename.replace('.', '[.]')}|line|行)[^\n]*\b{line_number}\b")

    def test_reads_latin1_titles_integer_events_and_genre_tuples(self):
        dataset = load_movielens(self.directory)
        self.assertIsInstance(dataset, Dataset)
        self.assertIsInstance(dataset.ratings, tuple)
        self.assertIsInstance(dataset.movies, dict)
        self.assertIsInstance(dataset.raw_counts, dict)
        self.assertEqual(dataset.duplicates_removed, 0)
        self.assertEqual(dataset.movies[1].title, "Café (1999)")
        self.assertEqual(dataset.movies[1].genres, ("Drama", "Comedy"))
        self.assertEqual(dataset.movies[2].genres, ("Action",))
        events = {event.event_id: event for event in dataset.ratings}
        self.assertEqual(set(events), {"2:1:0", "1:2:100"})
        self.assertEqual(events["2:1:0"].timestamp, 0)
        self.assertEqual(events["2:1:0"].rating, 5)
        self.assertEqual(events["1:2:100"].user_id, 1)

    def test_exact_duplicate_events_are_deduplicated_and_counted(self):
        self.write_files(ratings="1::1::4::10\n1::1::4::10\n2::2::5::11\n1::1::4::10\n")
        dataset = load_movielens(self.directory)
        self.assertEqual(dataset.duplicates_removed, 2)
        self.assertEqual({event.event_id for event in dataset.ratings}, {"1:1:10", "2:2:11"})
        self.assertEqual(len(dataset.ratings), 2)

    def test_conflicting_same_event_rating_is_rejected_at_conflict_line(self):
        self.write_files(ratings="1::1::4::10\n1::1::5::10\n")
        self.assert_error_at_line("ratings.dat", 2)

    def test_different_times_for_same_user_item_are_distinct_events(self):
        self.write_files(ratings="1::1::4::10\n1::1::5::11\n")
        dataset = load_movielens(self.directory)
        self.assertEqual(dataset.duplicates_removed, 0)
        self.assertEqual({event.event_id for event in dataset.ratings}, {"1:1:10", "1:1:11"})

    def test_unknown_item_is_rejected_with_source_line(self):
        self.write_files(ratings="1::1::4::10\n1::99::5::11\n")
        self.assert_error_at_line("ratings.dat", 2)

    def test_invalid_ratings_rows_are_not_silently_dropped(self):
        invalid_rows = (
            "",
            "1::1::5",
            "1::1::5::11::extra",
            "0::1::5::11",
            "-1::1::5::11",
            "True::1::5::11",
            "1::0::5::11",
            "1::1::0::11",
            "1::1::6::11",
            "1::1::4.0::11",
            "1::1::True::11",
            "1::1::5::-1",
            "1::1::5::11.5",
            "1::1::5::NaN",
        )
        for row in invalid_rows:
            with self.subTest(row=row):
                self.write_files(ratings="1::1::4::10\n" + row + "\n")
                self.assert_error_at_line("ratings.dat", 2)

    def test_invalid_movie_rows_are_not_silently_dropped(self):
        for row in ("", "3::Missing genres", "0::Zero::Drama", "True::Boolean::Drama", "3::Extra::Drama::field"):
            with self.subTest(row=row):
                self.write_files(movies="1::Valid::Drama\n" + row + "\n", ratings="1::1::4::10\n")
                self.assert_error_at_line("movies.dat", 2)

    def test_empty_input_files_are_rejected(self):
        for filename in ("movies.dat", "ratings.dat"):
            with self.subTest(filename=filename):
                self.write_files(movies="1::Valid::Drama\n", ratings="1::1::4::10\n")
                (self.directory / filename).write_bytes(b"")
                with self.assertRaises(ValueError):
                    load_movielens(self.directory)

    def test_rating_objects_are_immutable_and_slotted(self):
        rating = load_movielens(self.directory).ratings[0]
        self.assertFalse(hasattr(rating, "__dict__"))
        with self.assertRaises(FrozenInstanceError):
            rating.rating = 1


class SplitConfigurationTests(unittest.TestCase):
    def test_minimal_json_uses_documented_defaults(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"train_end": 100, "val_end": 200}), encoding="utf-8")
            config = load_config(path)
        self.assertEqual(config.train_end, 100)
        self.assertEqual(config.val_end, 200)
        self.assertEqual(config.positive_threshold, 4)
        self.assertEqual(config.seed, 20261206)
        self.assertEqual(config.val_cold_count, 100)
        self.assertEqual(config.test_cold_count, 100)
        self.assertEqual(config.ks, (20, 50))

    def test_json_accepts_explicit_valid_configuration(self):
        raw = {"train_end": 100, "val_end": 200, "positive_threshold": 5,
               "seed": 7, "val_cold_count": 2, "test_cold_count": 2, "ks": [1, 3]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            config = load_config(path)
        self.assertEqual(config.ks, (1, 3))
        self.assertEqual(config.seed, 7)
        self.assertEqual(config.positive_threshold, 5)

    def test_json_rejects_missing_boundaries_unknown_keys_and_wrong_top_level(self):
        cases = (
            {"val_end": 200},
            {"train_end": 100},
            {"train_end": 100, "val_end": 200, "silent_override": True},
            [],
            None,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for raw in cases:
                with self.subTest(raw=raw):
                    path.write_text(json.dumps(raw), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_config_rejects_bad_time_order_and_negative_times(self):
        for train_end, val_end in ((100, 100), (200, 100), (-1, 100), (0, -1)):
            with self.subTest(train_end=train_end, val_end=val_end):
                with self.assertRaises(ValueError):
                    SplitConfig(train_end=train_end, val_end=val_end)

    def test_config_rejects_boolean_and_noninteger_numeric_parameters(self):
        fields = ("train_end", "val_end", "positive_threshold", "seed", "val_cold_count", "test_cold_count")
        for field in fields:
            for value in (True, False, 1.0, "1", None):
                with self.subTest(field=field, value=value):
                    arguments = {"train_end": 100, "val_end": 200, field: value}
                    with self.assertRaises(ValueError):
                        SplitConfig(**arguments)

    def test_config_rejects_negative_cold_counts_and_invalid_ks(self):
        cases = (
            {"val_cold_count": -1},
            {"test_cold_count": -1},
            {"ks": (0,)},
            {"ks": (-1,)},
            {"ks": (True,)},
            {"ks": (1.0,)},
            {"ks": ("1",)},
            {"ks": (1, 1)},
        )
        for override in cases:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    SplitConfig(train_end=100, val_end=200, **override)

    def test_cold_selection_matches_fixed_hash_golden_membership(self):
        # Independently calculated SHA256 order for seed 7 and IDs 1..8:
        # 4, 7, 3, 8, 2, 1, 5, 6. No observed ratings enter this selection.
        config = SplitConfig(train_end=100, val_end=200, seed=7, val_cold_count=2, test_cold_count=2)
        validation, test = select_cold_items(tuple(range(1, 9)), config)
        self.assertIsInstance(validation, tuple)
        self.assertIsInstance(test, tuple)
        self.assertEqual(set(validation), {4, 7})
        self.assertEqual(set(test), {3, 8})
        self.assertFalse(set(validation) & set(test))

    def test_cold_selection_is_stable_under_catalog_permutation(self):
        config = SplitConfig(train_end=100, val_end=200, seed=7, val_cold_count=2, test_cold_count=2)
        expected = select_cold_items(tuple(range(1, 9)), config)
        self.assertEqual(select_cold_items((8, 3, 5, 1, 7, 2, 6, 4), config), expected)

    def test_cold_selection_preserves_at_least_one_nonheldout_item(self):
        for validation_count, test_count in ((1, 1), (2, 1)):
            with self.subTest(counts=(validation_count, test_count)):
                config = SplitConfig(train_end=100, val_end=200,
                                     val_cold_count=validation_count, test_cold_count=test_count)
                with self.assertRaises(ValueError):
                    select_cold_items((1, 2), config)
        empty_holdout = SplitConfig(train_end=100, val_end=200, val_cold_count=0, test_cold_count=0)
        self.assertEqual(select_cold_items((1,), empty_holdout), ((), ()))


class TemporalHoldoutTests(unittest.TestCase):
    @staticmethod
    def rating(user, item, score, time):
        return Rating(event_id=f"{user}:{item}:{time}", user_id=user, item_id=item,
                      rating=score, timestamp=time)

    @staticmethod
    def dataset(ratings):
        movies = {item: Movie(item_id=item, title=f"Synthetic item {item}", genres=("Demo",))
                  for item in range(1, 9)}
        return Dataset(ratings=tuple(ratings), movies=movies, raw_counts={}, duplicates_removed=0)

    def setUp(self):
        self.config = SplitConfig(train_end=100, val_end=200, positive_threshold=4,
                                  seed=7, val_cold_count=2, test_cold_count=2, ks=(1, 3))
        self.events = (
            self.rating(1, 1, 5, 99),
            self.rating(1, 2, 2, 100),
            self.rating(1, 1, 5, 199),
            self.rating(1, 2, 1, 200),
            self.rating(1, 4, 5, 10),
            self.rating(1, 3, 4, 11),
            self.rating(1, 3, 5, 100),
            self.rating(1, 4, 5, 200),
            self.rating(1, 7, 4, 101),
            self.rating(1, 8, 4, 201),
            self.rating(2, 1, 5, 100),
            self.rating(1, 5, 5, 100),
        )

    @staticmethod
    def ids(events):
        return tuple(event.event_id for event in events)

    def test_exact_time_boundaries_and_cold_exclusions_have_hand_checked_ids(self):
        split = build_split(self.dataset(reversed(self.events)), self.config)
        self.assertEqual(self.ids(split.train), ("1:1:99",))
        self.assertEqual(self.ids(split.val), ("1:2:100", "1:5:100", "2:1:100", "1:7:101", "1:1:199"))
        self.assertEqual(self.ids(split.test), ("1:2:200", "1:8:201"))
        self.assertEqual(set(split.val_cold_ids), {4, 7})
        self.assertEqual(set(split.test_cold_ids), {3, 8})
        self.assertEqual(set(split.excluded), {"train_cold", "val_test_cold", "test_val_cold"})
        self.assertEqual(self.ids(split.excluded["train_cold"]), ("1:4:10", "1:3:11"))
        self.assertEqual(self.ids(split.excluded["val_test_cold"]), ("1:3:100",))
        self.assertEqual(self.ids(split.excluded["test_val_cold"]), ("1:4:200",))

    def test_all_events_are_accounted_for_once_in_retained_or_excluded_sets(self):
        split = build_split(self.dataset(self.events), self.config)
        groups = [split.train, split.val, split.test, *split.excluded.values()]
        actual = [event.event_id for group in groups for event in group]
        self.assertEqual(set(actual), set(self.ids(self.events)))
        self.assertEqual(len(actual), len(self.events))
        self.assertEqual(len(actual), len(set(actual)))
        for group in groups:
            self.assertIsInstance(group, tuple)

    def test_cold_interactions_never_enter_train_or_opposite_evaluation_split(self):
        split = build_split(self.dataset(self.events), self.config)
        both_cold = set(split.val_cold_ids) | set(split.test_cold_ids)
        self.assertFalse({event.item_id for event in split.train} & both_cold)
        self.assertFalse({event.item_id for event in split.val} & set(split.test_cold_ids))
        self.assertFalse({event.item_id for event in split.test} & set(split.val_cold_ids))

    def test_low_ratings_are_retained_and_positive_threshold_does_not_change_split(self):
        dataset = self.dataset(self.events)
        high = SplitConfig(train_end=100, val_end=200, positive_threshold=5,
                           seed=7, val_cold_count=2, test_cold_count=2, ks=(1, 3))
        low = SplitConfig(train_end=100, val_end=200, positive_threshold=1,
                          seed=7, val_cold_count=2, test_cold_count=2, ks=(1, 3))
        high_split, low_split = build_split(dataset, high), build_split(dataset, low)
        for field in ("train", "val", "test", "excluded", "val_cold_ids", "test_cold_ids"):
            self.assertEqual(getattr(high_split, field), getattr(low_split, field))
        self.assertIn("1:2:100", self.ids(high_split.val))
        self.assertIn("1:2:200", self.ids(high_split.test))

    def test_split_is_deterministic_under_event_permutation_and_preserves_input(self):
        dataset = self.dataset(self.events)
        original_events = dataset.ratings
        forward = build_split(dataset, self.config)
        reverse = build_split(self.dataset(reversed(self.events)), self.config)
        for field in ("train", "val", "test", "excluded", "val_cold_ids", "test_cold_ids"):
            self.assertEqual(getattr(forward, field), getattr(reverse, field))
        self.assertEqual(dataset.ratings, original_events)

    def test_user_without_retained_training_history_is_not_silently_removed(self):
        events = (self.rating(9, 4, 5, 10), self.rating(9, 1, 5, 150), self.rating(9, 2, 5, 210))
        split = build_split(self.dataset(events), self.config)
        self.assertEqual(split.train, ())
        self.assertEqual(self.ids(split.val), ("9:1:150",))
        self.assertEqual(self.ids(split.test), ("9:2:210",))
        self.assertEqual(self.ids(split.excluded["train_cold"]), ("9:4:10",))

    def test_cold_membership_does_not_depend_on_observed_ratings(self):
        first = build_split(self.dataset(self.events), self.config)
        changed = tuple(self.rating(event.user_id, event.item_id, 1 if event.rating > 1 else 5, event.timestamp)
                        for event in self.events)
        second = build_split(self.dataset(changed), self.config)
        self.assertEqual(first.val_cold_ids, second.val_cold_ids)
        self.assertEqual(first.test_cold_ids, second.test_cold_ids)

    def test_zero_holdout_keeps_all_events_in_temporal_partitions(self):
        config = SplitConfig(train_end=100, val_end=200, val_cold_count=0, test_cold_count=0)
        split = build_split(self.dataset(self.events), config)
        self.assertEqual(split.val_cold_ids, ())
        self.assertEqual(split.test_cold_ids, ())
        self.assertEqual(len(split.train) + len(split.val) + len(split.test), len(self.events))
        self.assertTrue(all(not events for events in split.excluded.values()))

    def test_duplicate_event_ids_in_prebuilt_dataset_are_rejected(self):
        repeated = self.rating(1, 1, 5, 10)
        with self.assertRaises(ValueError):
            build_split(self.dataset((repeated, repeated)), self.config)

    def test_unknown_item_reference_in_prebuilt_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            build_split(self.dataset((self.rating(1, 99, 5, 10),)), self.config)

    def test_prebuilt_rating_fields_are_strict_without_boolean_coercion(self):
        overrides = (
            {"user_id": True}, {"item_id": True}, {"rating": True}, {"timestamp": True},
            {"user_id": 0}, {"item_id": 0}, {"rating": 0}, {"rating": 6},
            {"timestamp": -1}, {"timestamp": 10.0}, {"event_id": "inconsistent-event-id"},
        )
        for override in overrides:
            with self.subTest(override=override):
                fields = {"event_id": "1:1:10", "user_id": 1, "item_id": 1, "rating": 5, "timestamp": 10}
                fields.update(override)
                with self.assertRaises(ValueError):
                    build_split(self.dataset((Rating(**fields),)), self.config)


if __name__ == "__main__":
    unittest.main(verbosity=2)
