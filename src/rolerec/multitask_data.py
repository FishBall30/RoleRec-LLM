"""Two observed-behaviour proxies with an explicit, stage-local horizon.

The second label is NOT CTR, conversation depth, or causal retention. It asks
whether a strictly later retained rating occurs within a fixed window. Only a
complete observation window is eligible; same-timestamp ratings do not count.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json

from .data import Rating, integer
from .ranking_data import ordered_unique_events

DEFAULT_HORIZON = 7 * 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class MultiTarget:
    event: Rating
    liked: int
    returned: int | None


def derive_targets(events, *, observation_end: int, horizon: int = DEFAULT_HORIZON,
                   positive_threshold: int = 4):
    """Return immutable rows and aggregate metadata; end is exclusive.

    Call separately for train/validation/test, AFTER the fixed cold holdout.
    We deliberately do not use a subsequent stage to fill an incomplete label.
    All events have a task-one label; task two is None when right censored.
    """
    integer(observation_end, "observation_end", 1)
    integer(horizon, "horizon", 1, 366 * 86400)
    integer(positive_threshold, "positive_threshold", 1, 5)
    source = ordered_unique_events(events)
    if any(e.timestamp >= observation_end for e in source):
        raise ValueError("event at or beyond exclusive observation_end")
    times = defaultdict(list)
    for event in source:
        times[event.user_id].append(event.timestamp)
    result = []
    for event in source:
        returned = None
        if event.timestamp + horizon < observation_end:
            later = bisect_right(times[event.user_id], event.timestamp)
            returned = int(later < len(times[event.user_id]) and
                           times[event.user_id][later] <= event.timestamp + horizon)
        result.append(MultiTarget(event, int(event.rating >= positive_threshold), returned))
    digest = hashlib.sha256()
    for row in result:
        digest.update(json.dumps([row.event.event_id, row.liked, row.returned],
                                 separators=(",", ":"), ensure_ascii=False).encode() + b"\n")
    available = [r.returned for r in result if r.returned is not None]
    return tuple(result), {
        "schema_version": 1, "events": len(result), "liked_positive": sum(r.liked for r in result),
        "return_eligible": len(available), "return_positive": sum(available),
        "return_negative": len(available) - sum(available),
        "right_censored": len(result) - len(available), "horizon_seconds": horizon,
        "observation_end_exclusive": observation_end, "targets_sha256": digest.hexdigest(),
        "return_definition": "strictly_later_retained_rating_in_same_stage_within_horizon",
        "same_timestamp_counts_as_return": False, "censored_label": None,
        "business_ground_truth": False,
    }
