"""Train-only positive histories with strict, auditable event-time prefixes.

Event-level methods are for local audits. Public metadata contains aggregate
counts and a canonical training-event digest, never user IDs or raw histories.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
import hashlib
import json

from .data import Rating, integer


def validated_event(event: Rating) -> Rating:
    """Detach and revalidate even a Rating whose frozen fields were bypassed.

    Descriptive IDs used by synthetic fixtures are allowed; identity collisions
    are checked separately. IDs are never treated as filesystem paths.
    """
    if not isinstance(event, Rating):
        raise ValueError("events must contain Rating objects")
    result = Rating(event.event_id, event.user_id, event.item_id, event.rating, event.timestamp)
    if result.event_id.strip() != result.event_id or any(ord(c) < 32 or ord(c) == 127 for c in result.event_id):
        raise ValueError("event_id must not have outer whitespace or control characters")
    try:
        result.event_id.encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("event_id must be valid UTF-8 text") from exc
    return result


def ordered_unique_events(events: Iterable[Rating]) -> tuple[Rating, ...]:
    """Validate all ratings, including low ratings, and preserve distinct times."""
    try:
        source = iter(events)
    except TypeError as exc:
        raise ValueError("events must be iterable") from exc
    rows, event_ids, identities = [], set(), set()
    for raw in source:
        event = validated_event(raw)
        identity = (event.user_id, event.item_id, event.timestamp)
        if event.event_id in event_ids or identity in identities:
            raise ValueError("duplicate event ID or user/item/timestamp identity")
        event_ids.add(event.event_id)
        identities.add(identity)
        rows.append(event)
    return tuple(sorted(rows, key=lambda e: (e.timestamp, e.user_id, e.item_id, e.event_id)))


def events_sha256(events: Iterable[Rating]) -> str:
    """SHA256 of sorted compact JSON records + LF, using every rating field."""
    return _ordered_digest(ordered_unique_events(events))


def _ordered_digest(events: Iterable[Rating]) -> str:
    digest = hashlib.sha256()
    for e in events:
        row = {"event_id": e.event_id, "user_id": e.user_id, "item_id": e.item_id,
               "rating": e.rating, "timestamp": e.timestamp}
        digest.update((json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                  allow_nan=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


class PositiveHistoryIndex:
    """Use < query timestamp during training and frozen train history at eval.

    Equal-time events are all excluded by bisect_left, regardless of input row
    order. Repeated items at earlier, distinct timestamps remain separate events.
    """

    def __init__(self, train_events: Iterable[Rating], threshold: int, max_length: int):
        self.threshold = integer(threshold, "threshold", 1, 5)
        self.max_length = integer(max_length, "max_length", 1, 10000)
        rows = ordered_unique_events(train_events)
        self.train_events_sha256 = _ordered_digest(rows)
        positive: dict[int, list[Rating]] = defaultdict(list)
        users, items, positive_items = set(), set(), set()
        for event in rows:
            users.add(event.user_id)
            items.add(event.item_id)
            if event.rating >= self.threshold:
                positive[event.user_id].append(event)
                positive_items.add(event.item_id)
        self._events = {user: tuple(events) for user, events in positive.items()}
        self._timestamps = {user: tuple(e.timestamp for e in events) for user, events in self._events.items()}
        positive_count = sum(len(events) for events in self._events.values())
        self._metadata = {
            "schema_version": 1, "train_events_sha256": self.train_events_sha256,
            "hash_protocol": "sha256_utf8_sorted_compact_json_record_plus_lf_all_train_fields",
            "event_order": "timestamp_then_user_id_then_item_id_then_event_id_text",
            "positive_threshold": self.threshold, "max_length": self.max_length,
            "train_event_count": len(rows), "train_positive_event_count": positive_count,
            "train_user_count": len(users), "train_item_count": len(items),
            "positive_history_user_count": len(self._events), "positive_history_item_count": len(positive_items),
            "train_users_without_positive_history": len(users) - len(self._events),
            "frozen_retained_event_count": sum(min(len(events), self.max_length) for events in self._events.values()),
            "prefix_rule": "positive_training_timestamp_strictly_less_than_query_timestamp",
            "same_timestamp_rule": "exclude_all_equal_timestamp_events",
            "evaluation_history": "frozen_positive_train_history_no_validation_or_test_events",
            "repeated_item_policy": "keep_distinct_earlier_events_not_unique_item_set",
            "public_metadata_contains_user_records": False,
        }

    def prefix_events(self, user_id: int, timestamp: int) -> tuple[Rating, ...]:
        integer(user_id, "user_id", 1)
        integer(timestamp, "timestamp")
        events = self._events.get(user_id, ())
        end = bisect_left(self._timestamps.get(user_id, ()), timestamp)
        return events[max(0, end - self.max_length):end]

    def frozen_events(self, user_id: int) -> tuple[Rating, ...]:
        integer(user_id, "user_id", 1)
        return self._events.get(user_id, ())[-self.max_length:]

    def prefix(self, user_id: int, timestamp: int) -> tuple[int, ...]:
        return tuple(event.item_id for event in self.prefix_events(user_id, timestamp))

    def frozen(self, user_id: int) -> tuple[int, ...]:
        return tuple(event.item_id for event in self.frozen_events(user_id))

    def metadata(self) -> dict:
        return dict(self._metadata)
