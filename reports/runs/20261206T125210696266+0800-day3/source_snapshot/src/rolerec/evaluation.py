"""Train-only popularity evaluation with local, per-event prediction evidence.

The catalog is assumed statically available. An evaluation event has one binary
relevant item; train-seen items are filtered except for that event's target.
Prediction files contain user-level data and are intended for local storage.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .split import Split, SplitConfig


def _validated_ks(ks: Iterable[int]) -> tuple[int, ...]:
    values = tuple(ks)
    if not values or any(type(k) is not int or k <= 0 for k in values):
        raise ValueError("ks must contain positive integers, excluding bool")
    if len(set(values)) != len(values):
        raise ValueError("ks must not contain duplicates")
    return values


def _metric_names(ks: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(name for k in ks for name in (f"recall@{k}", f"ndcg@{k}"))


def binary_ranking_metrics(
    ranked_ids: Iterable[Any], positive_ids: Iterable[Any], ks: Iterable[int]
) -> dict[str, float]:
    """Return binary Recall/NDCG; absent targets remain in the recall denominator.

    Positive IDs are normalized to a set. Ranked IDs must be unique, including
    entries beyond max(K). An empty relevant set has no defined recall and is
    rejected; an empty ranking with a nonempty relevant set scores zero.
    """
    cutoffs = _validated_ks(ks)
    ranked = tuple(ranked_ids)
    try:
        positives = set(positive_ids)
        unique_ranked = set(ranked)
    except TypeError as exc:
        raise ValueError("item IDs must be hashable") from exc
    if not positives:
        raise ValueError("positive_ids must not be empty")
    if len(unique_ranked) != len(ranked):
        raise ValueError("ranked_ids must not contain duplicates")
    hit_ranks = [rank for rank, item in enumerate(ranked, 1) if item in positives]
    discounted_prefix = [0.0]
    for rank in hit_ranks:
        discounted_prefix.append(discounted_prefix[-1] + 1.0 / math.log2(rank + 1))
    ideal_prefix = [0.0]
    for rank in range(1, min(max(cutoffs), len(positives)) + 1):
        ideal_prefix.append(ideal_prefix[-1] + 1.0 / math.log2(rank + 1))
    metrics: dict[str, float] = {}
    for k in cutoffs:
        hits = bisect_right(hit_ranks, k)
        metrics[f"recall@{k}"] = hits / len(positives)
        metrics[f"ndcg@{k}"] = discounted_prefix[hits] / ideal_prefix[min(k, len(positives))]
    return metrics


def _single_target_metrics(rank: int, ks: tuple[int, ...]) -> dict[str, float]:
    discount = 1.0 / math.log2(rank + 1)
    metrics: dict[str, float] = {}
    for k in ks:
        hit = rank <= k
        metrics[f"recall@{k}"] = 1.0 if hit else 0.0
        metrics[f"ndcg@{k}"] = discount if hit else 0.0
    return metrics


def _new_slices(metric_names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    names = ["all", "warm_item", "cold_item", "existing_user", "new_user"]
    names.extend(
        f"{item}/{user}"
        for item in ("warm_item", "cold_item")
        for user in ("existing_user", "new_user")
    )
    return {name: {"count": 0, "sums": {metric: 0.0 for metric in metric_names}} for name in names}


def _finish_slices(slices: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, values in slices.items():
        count = values["count"]
        result[name] = {
            "count": count,
            "metrics": {metric: total / count if count else None for metric, total in values["sums"].items()},
            "excluded_reason": None if count else "no_eligible_queries_in_slice",
        }
    return result


def _catalog_ids(catalog: Mapping[int, Any] | Iterable[int]) -> tuple[int, ...]:
    ids = tuple(catalog)
    if not ids or any(type(item) is not int or item <= 0 for item in ids):
        raise ValueError("catalog must contain positive integer item IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("catalog item IDs must be unique")
    return ids


def evaluate_popularity(
    split: Split,
    catalog: Mapping[int, Any] | Iterable[int],
    config: SplitConfig,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Write predictions and a user-free summary in a new output directory.

    Ranking is cached once per user within each phase, then released. This bounds
    rank-map memory by catalog size rather than users times catalog size. A seen
    target is restored using binary search without rescanning the catalog for
    each event. Existing output directories are always rejected; partial output
    from a failed run is retained and cannot be silently overwritten.
    """
    ks = _validated_ks(config.ks)
    metric_names = _metric_names(ks)
    threshold = config.positive_threshold
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError("positive_threshold must be a finite number excluding bool")
    catalog_ids = _catalog_ids(catalog)
    catalog_set = set(catalog_ids)
    val_cold = set(split.val_cold_ids)
    test_cold = set(split.test_cold_ids)
    if val_cold & test_cold:
        raise ValueError("validation and test cold item sets must be disjoint")
    if not (val_cold | test_cold) <= catalog_set:
        raise ValueError("cold item IDs must belong to the catalog")

    seen: dict[int, set[int]] = defaultdict(set)
    popularity: Counter[int] = Counter()
    train_count = 0
    for event in split.train:
        if event.item_id not in catalog_set:
            raise ValueError("training item is missing from the catalog")
        if event.item_id in val_cold or event.item_id in test_cold:
            raise ValueError("held-out cold item interaction leaked into training")
        if event.timestamp >= config.train_end:
            raise ValueError("training event is outside the declared training period")
        train_count += 1
        seen[event.user_id].add(event.item_id)
        if event.rating >= threshold:
            popularity[event.item_id] += 1
    global_rank = sorted(catalog_ids, key=lambda item: (-popularity[item], item))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "model": "train_positive_event_popularity",
        "protocol": {
            "query_unit": "one_heldout_positive_rating_event",
            "relevance": "one_binary_target_per_query",
            "positive_threshold": threshold,
            "ks": list(ks),
            "catalog_availability": "static_full_catalog_assumption_not_verified_release_dates",
            "candidate_filter": "exclude_opposite_phase_cold_items_and_train_seen_except_current_target",
            "history": "train_only_all_ratings_including_low_ratings",
            "score": "training_positive_event_count",
            "tie_break": "ascending_numeric_item_id",
            "cold_item": "phase_specific_artificial_item_holdout_not_all_naturally_unseen_items",
            "new_user": "no_training_event_of_any_rating",
            "aggregation": "macro_average_over_events_not_users",
            "prediction_order": "ascending_user_id_then_timestamp_then_event_id_text",
            "prediction_privacy": "user_level_predictions_are_local_only",
            "train_end": config.train_end,
            "val_end": config.val_end,
            "seed": config.seed,
            "val_cold_item_count": len(val_cold),
            "test_cold_item_count": len(test_cold),
        },
        "training": {
            "rating_event_count": train_count,
            "positive_event_count": sum(popularity.values()),
            "positive_item_count": len(popularity),
            "user_count": len(seen),
            "seen_item_count": len({item for items in seen.values() for item in items}),
        },
        "phases": {},
    }

    for phase, events, cold, opposite_cold in (
        ("val", split.val, val_cold, test_cold),
        ("test", split.test, test_cold, val_cold),
    ):
        phase_rank = [item for item in global_rank if item not in opposite_cold]
        phase_position = {item: index for index, item in enumerate(phase_rank)}
        by_user: dict[int, list[Any]] = defaultdict(list)
        heldout_users: set[int] = set()
        heldout_count = 0
        low_count = 0
        for event in events:
            if event.item_id not in phase_position:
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
        existing_users = 0
        new_users = 0
        max_k = max(ks)
        predictions_path = output / f"predictions.{phase}.jsonl"
        with predictions_path.open("x", encoding="utf-8", newline="\n") as predictions:
            for user in sorted(by_user):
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
                ordered_events = sorted(by_user[user], key=lambda event: (event.timestamp, str(event.event_id)))
                for event in ordered_events:
                    target = event.item_id
                    rank = rank_map.get(target)
                    if rank is None:
                        # Target is train-seen; restore only this query's target.
                        insertion = bisect_left(base_positions, phase_position[target])
                        rank = insertion + 1
                        candidate_count = len(base_rank) + 1
                        top_k = (
                            base_rank[:insertion] + [target] + base_rank[insertion : max_k - 1]
                            if insertion < max_k else base_top
                        )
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
                    prediction = {
                        "event_id": event.event_id,
                        "user_id": user,
                        "target_item_id": target,
                        "timestamp": event.timestamp,
                        "target_rank": rank,
                        "target_popularity": popularity[target],
                        "candidate_count": candidate_count,
                        "top_k": top_k,
                        "metrics": metrics,
                        "item_slice": item_slice,
                        "user_slice": user_slice,
                    }
                    predictions.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")

        query_count = slices["all"]["count"]
        evaluated_users = len(by_user)
        summary["phases"][phase] = {
            "heldout_event_count": heldout_count,
            "query_count": query_count,
            "heldout_low_rating_count": low_count,
            "excluded_queries": {"below_positive_threshold": low_count},
            "excluded_reason": None if query_count else "no_heldout_events_at_or_above_positive_threshold",
            "catalog_candidate_count_before_seen_filter": len(phase_rank),
            "candidate_count": {"min": min_candidates, "max": max_candidates},
            "coverage": {
                "heldout_user_count": len(heldout_users),
                "evaluated_user_count": evaluated_users,
                "evaluated_user_fraction": evaluated_users / len(heldout_users) if heldout_users else None,
                "evaluated_existing_user_count": existing_users,
                "evaluated_new_user_count": new_users,
                "positive_event_fraction": query_count / heldout_count if heldout_count else None,
            },
            "slices": _finish_slices(slices),
        }

    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary
