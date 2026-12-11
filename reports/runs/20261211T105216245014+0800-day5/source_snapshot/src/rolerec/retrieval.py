"""Target-blind scoring with the unchanged Day 2 full-catalog query protocol.

Scorers receive only a user ID and an immutable list of phase-eligible IDs.
Evaluation does not fit a model, select checkpoints, or add heldout history.
Actual MovieLens predictions must be kept in local, ignored storage by callers.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
import json
import math
from pathlib import Path
from typing import Any, Protocol

from .data import Rating, integer
from .evaluation import (
    _catalog_ids, _finish_slices, _metric_names, _new_slices,
    _single_target_metrics, _validated_ks,
)
from .split import Split, SplitConfig


class Scorer(Protocol):
    def score(self, user_id: int, candidate_ids: tuple[int, ...]) -> list[float]: ...


def _threshold(value: object) -> int:
    return integer(value, "positive_threshold", 1, 5)


class PopularityScorer:
    """Detached positive-event counts; the caller supplies training events only."""

    model_name = "train_positive_event_popularity"

    def __init__(self, train_events: Iterable[Rating], threshold: int):
        threshold = _threshold(threshold)
        counts: Counter[int] = Counter()
        event_ids: set[str] = set()
        for event in train_events:
            if not isinstance(event, Rating):
                raise ValueError("train_events must contain Rating objects")
            if event.event_id in event_ids:
                raise ValueError("duplicate training event ID")
            event_ids.add(event.event_id)
            if event.rating >= threshold:
                counts[event.item_id] += 1
        self._counts = dict(counts)

    def score(self, user_id: int, candidate_ids: tuple[int, ...]) -> list[float]:
        integer(user_id, "user_id", 1)
        ids = _catalog_ids(candidate_ids)
        return [float(self._counts.get(item, 0)) for item in ids]


def _cold_ids(values: Iterable[int], name: str) -> set[int]:
    ids = tuple(values)
    for item in ids:
        integer(item, name, 1)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate item IDs")
    return set(ids)


def _scores(scorer: Scorer, user_id: int, candidates: tuple[int, ...]) -> dict[int, float]:
    raw = scorer.score(user_id, candidates)
    if type(raw) is not list or len(raw) != len(candidates):
        raise ValueError("scorer.score must return a list with one score per candidate")
    scores: dict[int, float] = {}
    for item, value in zip(candidates, raw):
        if type(value) not in (int, float):
            raise ValueError("scorer scores must be finite numbers, excluding bool")
        try:
            value = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError("scorer scores must be finite numbers") from exc
        if not math.isfinite(value):
            raise ValueError("scorer scores must be finite numbers")
        scores[item] = value
    return scores


def evaluate_retriever(
    split: Split,
    catalog: Mapping[int, Any] | Iterable[int],
    config: SplitConfig,
    scorer: Scorer,
    output_dir: str | Path,
    phases: tuple[str, ...] = ("val", "test"),
    write_predictions: bool = True,
) -> dict[str, Any]:
    """Evaluate selected phases once per user, retaining Day 2 metrics/slices.

    A validation-only call never reads ``split.test``. It uses the test cold-ID
    metadata solely to exclude that disjoint holdout from validation candidates.
    Output must be new; failures retain partial evidence but never write a final
    success summary. ``write_predictions=False`` writes only aggregate JSON.
    """
    if (not isinstance(phases, (tuple, list)) or not phases
            or any(type(phase) is not str or phase not in ("val", "test") for phase in phases)
            or len(set(phases)) != len(phases)):
        raise ValueError("phases must be a nonempty unique sequence of val/test")
    phases = tuple(phases)
    if type(write_predictions) is not bool:
        raise ValueError("write_predictions must be bool")
    if not callable(getattr(scorer, "score", None)):
        raise ValueError("scorer must provide score(user_id, candidate_ids)")
    ks = _validated_ks(config.ks)
    metric_names = _metric_names(ks)
    threshold = _threshold(config.positive_threshold)
    catalog_ids = tuple(sorted(_catalog_ids(catalog)))
    catalog_set = set(catalog_ids)
    val_cold = _cold_ids(split.val_cold_ids, "val_cold_ids")
    test_cold = _cold_ids(split.test_cold_ids, "test_cold_ids")
    if val_cold & test_cold:
        raise ValueError("validation and test cold item sets must be disjoint")
    if not (val_cold | test_cold) <= catalog_set:
        raise ValueError("cold item IDs must belong to the catalog")

    seen: dict[int, set[int]] = defaultdict(set)
    positives: Counter[int] = Counter()
    event_ids: set[str] = set()
    train_count = 0
    for event in split.train:
        if not isinstance(event, Rating):
            raise ValueError("training events must be Rating objects")
        if event.event_id in event_ids:
            raise ValueError("duplicate event ID")
        event_ids.add(event.event_id)
        if event.item_id not in catalog_set:
            raise ValueError("training item is missing from the catalog")
        if event.item_id in val_cold or event.item_id in test_cold:
            raise ValueError("held-out cold item interaction leaked into training")
        if event.timestamp >= config.train_end:
            raise ValueError("training event is outside the declared training period")
        train_count += 1
        seen[event.user_id].add(event.item_id)
        if event.rating >= threshold:
            positives[event.item_id] += 1

    model_name = getattr(scorer, "model_name", type(scorer).__name__)
    if type(model_name) is not str or not model_name.strip():
        raise ValueError("scorer.model_name must be a nonempty string if supplied")
    is_popularity = isinstance(scorer, PopularityScorer)
    summary: dict[str, Any] = {
        "schema_version": 1, "model": model_name,
        "evaluated_phases": list(phases), "predictions_written": write_predictions,
        "protocol": {
            "query_unit": "one_heldout_positive_rating_event",
            "relevance": "one_binary_target_per_query",
            "positive_threshold": threshold, "ks": list(ks),
            "catalog_availability": "static_full_catalog_assumption_not_verified_release_dates",
            "candidate_filter": "exclude_opposite_phase_cold_items_and_train_seen_except_current_target",
            "history": "train_only_all_ratings_including_low_ratings",
            "score": "training_positive_event_count" if is_popularity else "scorer_provided_finite_scores",
            "tie_break": "ascending_numeric_item_id",
            "cold_item": "phase_specific_artificial_item_holdout_not_all_naturally_unseen_items",
            "new_user": "no_training_event_of_any_rating",
            "aggregation": "macro_average_over_events_not_users",
            "prediction_order": "ascending_user_id_then_timestamp_then_event_id_text",
            "prediction_privacy": "user_level_predictions_are_local_only",
            "scorer_input": "user_id_and_phase_catalog_ids_only_before_seen_filter_no_target",
            "train_end": config.train_end, "val_end": config.val_end, "seed": config.seed,
            "val_cold_item_count": len(val_cold), "test_cold_item_count": len(test_cold),
        },
        "training": {
            "rating_event_count": train_count, "positive_event_count": sum(positives.values()),
            "positive_item_count": len(positives), "user_count": len(seen),
            "seen_item_count": len({item for items in seen.values() for item in items}),
        },
        "phases": {},
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    for phase in phases:
        # Do not form an eager (split.val, split.test) tuple: selection may use
        # validation only, and test labels must remain inaccessible in that run.
        events = getattr(split, phase)
        cold, opposite_cold = (val_cold, test_cold) if phase == "val" else (test_cold, val_cold)
        phase_candidates = tuple(item for item in catalog_ids if item not in opposite_cold)
        phase_set = set(phase_candidates)
        by_user: dict[int, list[Rating]] = defaultdict(list)
        heldout_users: set[int] = set()
        heldout_count = low_count = 0
        for event in events:
            if not isinstance(event, Rating):
                raise ValueError(f"{phase} events must be Rating objects")
            if event.event_id in event_ids:
                raise ValueError("duplicate event ID")
            event_ids.add(event.event_id)
            if event.item_id not in phase_set:
                raise ValueError(f"{phase} target is missing from its allowed catalog")
            if phase == "val" and not config.train_end <= event.timestamp < config.val_end:
                raise ValueError("validation event is outside the declared validation period")
            if phase == "test" and event.timestamp < config.val_end:
                raise ValueError("test event is outside the declared test period")
            heldout_count += 1
            heldout_users.add(event.user_id)
            if event.rating >= threshold:
                by_user[event.user_id].append(event)
            else:
                low_count += 1

        slices = _new_slices(metric_names)
        min_candidates: int | None = None
        max_candidates: int | None = None
        existing_users = new_users = 0
        max_k = max(ks)
        stream_context = ((output / f"predictions.{phase}.jsonl").open("x", encoding="utf-8", newline="\n")
                          if write_predictions else nullcontext(None))
        with stream_context as predictions:
            for user in sorted(by_user):
                scores = _scores(scorer, user, phase_candidates)
                phase_rank = sorted(phase_candidates, key=lambda item: (-scores[item], item))
                phase_position = {item: index for index, item in enumerate(phase_rank)}
                user_seen = seen.get(user, set())
                user_slice = "existing_user" if user in seen else "new_user"
                if user_slice == "existing_user":
                    existing_users += 1
                else:
                    new_users += 1
                base_rank = [item for item in phase_rank if item not in user_seen]
                rank_map = {item: index + 1 for index, item in enumerate(base_rank)}
                base_positions = [phase_position[item] for item in base_rank]
                base_top = base_rank[:max_k]
                for event in sorted(by_user[user], key=lambda row: (row.timestamp, str(row.event_id))):
                    target = event.item_id
                    rank = rank_map.get(target)
                    if rank is None:
                        insertion = bisect_left(base_positions, phase_position[target])
                        rank = insertion + 1
                        candidate_count = len(base_rank) + 1
                        top_k = (base_rank[:insertion] + [target] + base_rank[insertion:max_k - 1]
                                 if insertion < max_k else base_top)
                    else:
                        candidate_count = len(base_rank)
                        top_k = base_top
                    metrics = _single_target_metrics(rank, ks)
                    item_slice = "cold_item" if target in cold else "warm_item"
                    for name in ("all", item_slice, user_slice, f"{item_slice}/{user_slice}"):
                        slices[name]["count"] += 1
                        for metric, value in metrics.items():
                            slices[name]["sums"][metric] += value
                    min_candidates = candidate_count if min_candidates is None else min(min_candidates, candidate_count)
                    max_candidates = candidate_count if max_candidates is None else max(max_candidates, candidate_count)
                    if predictions is not None:
                        prediction = {
                            "event_id": event.event_id, "user_id": user, "target_item_id": target,
                            "timestamp": event.timestamp, "target_rank": rank, "target_score": scores[target],
                            "candidate_count": candidate_count, "top_k": top_k, "metrics": metrics,
                            "item_slice": item_slice, "user_slice": user_slice,
                        }
                        if is_popularity:
                            prediction["target_popularity"] = int(scores[target])
                        predictions.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")

        query_count = slices["all"]["count"]
        evaluated_users = len(by_user)
        summary["phases"][phase] = {
            "heldout_event_count": heldout_count, "query_count": query_count,
            "heldout_low_rating_count": low_count,
            "excluded_queries": {"below_positive_threshold": low_count},
            "excluded_reason": None if query_count else "no_heldout_events_at_or_above_positive_threshold",
            "catalog_candidate_count_before_seen_filter": len(phase_candidates),
            "candidate_count": {"min": min_candidates, "max": max_candidates},
            "coverage": {
                "heldout_user_count": len(heldout_users), "evaluated_user_count": evaluated_users,
                "evaluated_user_fraction": evaluated_users / len(heldout_users) if heldout_users else None,
                "evaluated_existing_user_count": existing_users, "evaluated_new_user_count": new_users,
                "positive_event_fraction": query_count / heldout_count if heldout_count else None,
            },
            "slices": _finish_slices(slices),
        }
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary
