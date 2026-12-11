"""Hand-specified time-prefix and training provenance checks; synthetic only."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rolerec.data import Rating
from rolerec.ranking_data import PositiveHistoryIndex, events_sha256


def fixture():
    return (
        Rating("early", 11, 101, 5, 1), Rating("low", 11, 999, 2, 2),
        Rating("middle", 11, 102, 4, 3), Rating("repeat-item", 11, 101, 5, 5),
        Rating("same-z", 11, 104, 5, 6), Rating("same-a", 11, 103, 4, 6),
        Rating("negative-only", 22, 201, 1, 1), Rating("other-user", 33, 303, 4, 0),
    )


class PositiveHistoryTests(unittest.TestCase):
    def test_strict_prefix_excludes_target_future_and_all_same_second_events(self):
        index = PositiveHistoryIndex(fixture(), 4, 3)
        self.assertEqual((), index.prefix(11, 1))
        self.assertEqual((101,), index.prefix(11, 3))
        self.assertEqual((101, 102, 101), index.prefix(11, 6))
        self.assertEqual((101, 103, 104), index.prefix(11, 7))
        self.assertEqual((101, 103, 104), index.frozen(11))
        self.assertEqual(("early", "middle", "repeat-item"), tuple(e.event_id for e in index.prefix_events(11, 6)))
        self.assertTrue(all(e.timestamp < 6 for e in index.prefix_events(11, 6)))

    def test_same_item_earlier_event_is_kept_and_not_deduplicated(self):
        index = PositiveHistoryIndex(fixture(), 4, 100)
        self.assertEqual((101, 102, 101, 103, 104), index.frozen(11))
        self.assertEqual(5, len(index.frozen_events(11)))

    def test_input_order_does_not_affect_history_hash_or_metadata(self):
        first = PositiveHistoryIndex(fixture(), 4, 3)
        second = PositiveHistoryIndex(reversed(fixture()), 4, 3)
        self.assertEqual(first.metadata(), second.metadata())
        self.assertEqual(first.prefix_events(11, 7), second.prefix_events(11, 7))
        # Independent explicit ordering and byte serialization for this fixture.
        rows = [fixture()[i] for i in (7, 0, 6, 1, 2, 3, 5, 4)]
        raw = b"".join((json.dumps({"event_id": e.event_id, "user_id": e.user_id,
            "item_id": e.item_id, "rating": e.rating, "timestamp": e.timestamp},
            sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for e in rows)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), first.train_events_sha256)

    def test_low_ratings_are_excluded_from_history_but_bound_by_training_hash(self):
        rows = list(fixture());original = PositiveHistoryIndex(rows, 4, 3)
        rows[1] = replace(rows[1], rating=3)
        changed = PositiveHistoryIndex(rows, 4, 3)
        self.assertEqual(original.frozen(11), changed.frozen(11))
        self.assertNotEqual(original.train_events_sha256, changed.train_events_sha256)
        self.assertEqual((), changed.frozen(22))
        self.assertEqual((), changed.frozen(9999))

    def test_metadata_is_aggregate_and_returned_copy(self):
        index = PositiveHistoryIndex(fixture(), 4, 3)
        metadata = index.metadata()
        self.assertEqual(8, metadata["train_event_count"])
        self.assertEqual(6, metadata["train_positive_event_count"])
        self.assertEqual(3, metadata["train_user_count"])
        self.assertEqual(1, metadata["train_users_without_positive_history"])
        self.assertTrue(all(not isinstance(value, (dict, list, tuple)) for value in metadata.values()))
        metadata["train_event_count"] = 1234
        self.assertEqual(8, index.metadata()["train_event_count"])

    def test_duplicate_event_or_identity_and_bad_rating_objects_are_rejected(self):
        event = fixture()[0]
        for rows in ([event, event], [event, replace(event, item_id=102)],
                     [event, replace(event, event_id="different-id")], [object()], [dict(user_id=1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                PositiveHistoryIndex(rows, 4, 3)
        forged = replace(event)
        object.__setattr__(forged, "timestamp", True)
        with self.assertRaises(ValueError):
            PositiveHistoryIndex([forged], 4, 3)
        for bad_id in (" spaced", "line\nbreak", "\ud800"):
            with self.subTest(bad_id=repr(bad_id)), self.assertRaises(ValueError):
                PositiveHistoryIndex([replace(event, event_id=bad_id)], 4, 3)

    def test_empty_history_and_invalid_query_arguments(self):
        index = PositiveHistoryIndex([], 4, 1)
        self.assertEqual(hashlib.sha256(b"").hexdigest(), index.train_events_sha256)
        self.assertEqual((), index.prefix(1, 0))
        self.assertEqual((), index.frozen(1))
        for threshold, length in ((True, 2), (4, 0), (4, True), (0, 3), (6, 3)):
            with self.assertRaises(ValueError):
                PositiveHistoryIndex([], threshold, length)
        for user, timestamp in ((True, 2), (0, 2), (1, -1), (1, 1.0), (1, True)):
            with self.assertRaises(ValueError):
                index.prefix(user, timestamp)

    def test_index_detaches_original_rating_objects(self):
        event = Rating("detached", 1, 2, 5, 3)
        index = PositiveHistoryIndex([event], 4, 2)
        digest = index.train_events_sha256
        object.__setattr__(event, "item_id", 999)
        self.assertEqual((2,), index.frozen(1))
        self.assertEqual(digest, index.train_events_sha256)


if __name__ == "__main__":
    unittest.main()
