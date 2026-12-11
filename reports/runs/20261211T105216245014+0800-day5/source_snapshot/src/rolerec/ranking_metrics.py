"""Observed-rating binary evaluation, separate from full-catalog retrieval.

All heldout ratings are scored: high ratings are positives and other observed
ratings are negatives. Unobserved pairs are not sampled or labeled negative.
Only aggregate summaries are suitable for public real-data reports; prediction
paths are caller-controlled local storage, subject to the dataset's license.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
import json
import math
from pathlib import Path
from typing import Any, Protocol

from .data import Rating, integer
from .evaluation import _catalog_ids
from .ranking_data import events_sha256, ordered_unique_events
from .retrieval import _cold_ids
from .split import Split, SplitConfig


class PairScorer(Protocol):
    def score_pairs(self, user_ids: tuple[int, ...], item_ids: tuple[int, ...]) -> list[float]: ...


def _binary_inputs(labels: Iterable[int], logits: Iterable[float]) -> tuple[tuple[int, ...], tuple[float, ...]]:
    try:
        labels, raw = tuple(labels), tuple(logits)
    except TypeError as exc:
        raise ValueError("labels and logits must be iterable") from exc
    if len(labels) != len(raw):
        raise ValueError("labels and logits must have equal lengths")
    if any(type(label) is not int or label not in (0, 1) for label in labels):
        raise ValueError("labels must be integer zero or one, excluding bool")
    values = []
    for value in raw:
        if type(value) not in (int, float):
            raise ValueError("logits must be finite numbers, excluding bool")
        try:
            converted = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError("logits must be finite numbers") from exc
        if not math.isfinite(converted):
            raise ValueError("logits must be finite numbers")
        values.append(converted)
    return labels, tuple(values)


def binary_auc(labels: Iterable[int], logits: Iterable[float]) -> float | None:
    """P(positive score > negative score) + 0.5 P(tie), O(n log n)."""
    labels, logits = _binary_inputs(labels, logits)
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(zip(logits, labels))
    twice_wins = below_negatives = index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        tie_positive = sum(label for _, label in ordered[index:end])
        tie_negative = end - index - tie_positive
        twice_wins += tie_positive * (2 * below_negatives + tie_negative)
        below_negatives += tie_negative
        index = end
    return twice_wins / (2 * positives * negatives)


def binary_logloss(labels: Iterable[int], logits: Iterable[float]) -> float | None:
    """Stable mean BCE from logits; single-class samples are still defined."""
    labels, logits = _binary_inputs(labels, logits)
    count = len(labels)
    if not count:
        return None
    # Divide before summing: finite 1e308 losses must not overflow their mean.
    return math.fsum((max(z if y == 0 else -z, 0.0) + math.log1p(math.exp(-abs(z)))) / count
                     for y, z in zip(labels, logits))


def group_auc(user_ids: Iterable[int], labels: Iterable[int], logits: Iterable[float]) -> dict[str, Any]:
    """GAUC weights each eligible user's AUC by that user's event count.

    A user is eligible only when this slice contains both labels. Coverage uses
    all observed events/users in this slice, including excluded single-class
    users. It does not use number of positive-negative pairs as the weight.
    """
    labels, logits = _binary_inputs(labels, logits)
    try:
        users = tuple(user_ids)
    except TypeError as exc:
        raise ValueError("user_ids must be iterable") from exc
    if len(users) != len(labels):
        raise ValueError("user_ids and labels must have equal lengths")
    groups: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for user, label, logit in zip(users, labels, logits):
        integer(user, "user_id", 1)
        groups[user].append((label, logit))
    eligible = []
    excluded_users = excluded_events = 0
    for rows in groups.values():
        auc = binary_auc((y for y, _ in rows), (z for _, z in rows))
        if auc is None:
            excluded_users += 1
            excluded_events += len(rows)
        else:
            eligible.append((len(rows), auc))
    eligible_events = sum(count for count, _ in eligible)
    value = math.fsum((count / eligible_events) * auc for count, auc in eligible) if eligible_events else None
    return {
        "value": value,
        "total_users": len(groups), "eligible_users": len(eligible),
        "excluded_single_class_users": excluded_users,
        "total_events": len(users), "eligible_events": eligible_events,
        "excluded_single_class_events": excluded_events,
        "event_coverage": eligible_events / len(users) if users else None,
        "user_coverage": len(eligible) / len(groups) if groups else None,
        "weighting": "eligible_user_observed_event_count",
    }


def _slice_summary(rows: list[tuple[int, int, float]]) -> dict[str, Any]:
    users = [row[0] for row in rows]
    labels = [row[1] for row in rows]
    logits = [row[2] for row in rows]
    pos, count = sum(labels), len(rows)
    grouped = group_auc(users, labels, logits)
    auc = binary_auc(labels, logits)
    logloss = binary_logloss(labels, logits)
    return {
        "count": count, "pos": pos, "neg": count - pos,
        "metrics": {"auc": auc, "gauc": grouped.pop("value"), "logloss": logloss},
        "gauc_coverage": grouped,
        "excluded_reason": "no_observed_events_in_slice" if not count else None,
        "metric_undefined_reasons": {
            "auc": None if auc is not None else ("empty_slice" if not count else "single_class_slice"),
            "gauc": None if grouped["eligible_users"] else ("empty_slice" if not count else "no_two_class_users_in_slice"),
            "logloss": None if count else "empty_slice",
        },
    }


def _slice_names() -> tuple[str, ...]:
    return ("all", "warm_item", "cold_item", "existing_user", "new_user", *(
        f"{item}/{user}" for item in ("warm_item", "cold_item") for user in ("existing_user", "new_user")))


def _pair_logits(scorer: PairScorer, batch: tuple[Rating, ...]) -> tuple[float, ...]:
    values = scorer.score_pairs(tuple(e.user_id for e in batch), tuple(e.item_id for e in batch))
    if type(values) is not list or len(values) != len(batch):
        raise ValueError("score_pairs must return a list with one finite logit per observed event")
    # Dummy zeros validate numeric outputs only; no observed labels go to scorer.
    return _binary_inputs((0 for _ in batch), values)[1]


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


def evaluate_observed(
    split: Split,
    catalog: Mapping[int, Any] | Iterable[int],
    config: SplitConfig,
    scorer: PairScorer,
    output_dir: str | Path,
    phases: tuple[str, ...] = ("val", "test"),
    write_predictions: bool = True,
) -> dict[str, Any]:
    """Evaluate selected observed-rating phases without fitting or label input.

    Validation-only evaluation never accesses split.test, even to validate it.
    It may read test cold-ID metadata, needed for the existing holdout protocol.
    Train-seen heldout pairs are retained; this is observed-label classification,
    not a full-catalog ranking query. Partial failures never write summary.json.
    """
    if (not isinstance(phases, (tuple, list)) or not phases
            or any(type(p) is not str or p not in ("val", "test") for p in phases)
            or len(set(phases)) != len(phases)):
        raise ValueError("phases must be a nonempty unique sequence of val/test")
    if type(write_predictions) is not bool:
        raise ValueError("write_predictions must be bool")
    if not callable(getattr(scorer, "score_pairs", None)):
        raise ValueError("scorer must provide score_pairs(user_ids, item_ids)")
    threshold = integer(config.positive_threshold, "positive_threshold", 1, 5)
    integer(config.train_end, "train_end")
    integer(config.val_end, "val_end")
    if config.train_end >= config.val_end:
        raise ValueError("train_end must be before val_end")
    catalog_set = set(_catalog_ids(catalog))
    val_cold = _cold_ids(split.val_cold_ids, "val_cold_ids")
    test_cold = _cold_ids(split.test_cold_ids, "test_cold_ids")
    if val_cold & test_cold or not (val_cold | test_cold) <= catalog_set:
        raise ValueError("cold item sets must be disjoint subsets of the catalog")
    train = ordered_unique_events(split.train)
    event_ids = {e.event_id for e in train}
    train_users = {e.user_id for e in train}
    for e in train:
        if e.item_id not in catalog_set or e.item_id in val_cold | test_cold:
            raise ValueError("training item is missing or belongs to a cold holdout")
        if e.timestamp >= config.train_end:
            raise ValueError("training event is outside the training period")
    model_name = getattr(scorer, "model_name", type(scorer).__name__)
    if type(model_name) is not str or not model_name.strip():
        raise ValueError("scorer model_name must be a nonempty string")
    summary = {
        "schema_version": 1, "model": model_name, "evaluated_phases": list(phases),
        "predictions_written": write_predictions,
        "protocol": {
            "query_unit": "one_observed_heldout_rating_event",
            "positive_threshold": threshold,
            "negative_definition": "observed_rating_below_threshold_not_unobserved_item",
            "negative_sampling": "none", "score": "finite_binary_classification_logit",
            "scorer_input": "user_ids_and_observed_item_ids_only_no_labels_no_timestamps",
            "auc": "positive_negative_pair_win_probability_ties_half",
            "gauc": "event_count_weighted_mean_of_two_class_user_AUCs_within_each_slice",
            "logloss": "stable_binary_cross_entropy_from_logits_event_mean",
            "single_class_slice": "auc_null_gauc_null_logloss_defined",
            "empty_slice": "all_metrics_null",
            "cold_item": "phase_specific_artificial_holdout_not_all_naturally_unseen_items",
            "warm_item": "not_in_phase_specific_artificial_cold_holdout",
            "new_user": "no_training_event_of_any_rating",
            "history": "scorer_must_use_frozen_training_only_history",
            "observed_pair_filter": "no_train_seen_filter_no_target_resampling",
            "opposite_cold_holdout": "must_already_be_absent_from_phase_events",
            "prediction_order": "user_id_then_timestamp_then_event_id_text_then_item_id",
            "prediction_privacy": "user_level_predictions_are_local_only_caller_enforces_path",
            "train_end": config.train_end, "val_end": config.val_end,
        },
        "training": {
            "rating_event_count": len(train), "positive_event_count": sum(e.rating >= threshold for e in train),
            "user_count": len(train_users), "item_count": len({e.item_id for e in train}),
            "events_sha256": events_sha256(train),
        },
        "phases": {},
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    for phase in phases:
        # Lazy per-phase access is essential for validation-only model selection.
        events = ordered_unique_events(getattr(split, phase))
        cold, opposite = (val_cold, test_cold) if phase == "val" else (test_cold, val_cold)
        for event in events:
            if event.event_id in event_ids:
                raise ValueError("duplicate event ID across selected splits")
            event_ids.add(event.event_id)
            if event.item_id not in catalog_set or event.item_id in opposite:
                raise ValueError("heldout target is missing or in the opposite cold holdout")
            if phase == "val" and not config.train_end <= event.timestamp < config.val_end:
                raise ValueError("validation event is outside its period")
            if phase == "test" and event.timestamp < config.val_end:
                raise ValueError("test event is outside its period")
        ordered = tuple(sorted(events, key=lambda e: (e.user_id, e.timestamp, e.event_id, e.item_id)))
        slices: dict[str, list[tuple[int, int, float]]] = {name: [] for name in _slice_names()}
        context = ((output / f"predictions.{phase}.jsonl").open("x", encoding="utf-8", newline="\n")
                   if write_predictions else nullcontext(None))
        with context as predictions:
            for offset in range(0, len(ordered), 1024):
                batch = ordered[offset:offset + 1024]
                logits = _pair_logits(scorer, batch)
                for event, logit in zip(batch, logits):
                    label = int(event.rating >= threshold)
                    item_slice = "cold_item" if event.item_id in cold else "warm_item"
                    user_slice = "existing_user" if event.user_id in train_users else "new_user"
                    for name in ("all", item_slice, user_slice, f"{item_slice}/{user_slice}"):
                        slices[name].append((event.user_id, label, logit))
                    if predictions is not None:
                        row = {"event_id": event.event_id, "user_id": event.user_id, "item_id": event.item_id,
                               "rating": event.rating, "timestamp": event.timestamp, "label": label,
                               "logit": logit, "probability": _sigmoid(logit),
                               "item_slice": item_slice, "user_slice": user_slice}
                        predictions.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        users = {e.user_id for e in ordered}
        summary["phases"][phase] = {
            "heldout_event_count": len(ordered), "query_count": len(ordered),
            "positive_event_count": sum(e.rating >= threshold for e in ordered),
            "negative_event_count": sum(e.rating < threshold for e in ordered),
            "coverage": {"heldout_user_count": len(users), "evaluated_user_count": len(users),
                         "evaluated_existing_user_count": len(users & train_users),
                         "evaluated_new_user_count": len(users - train_users)},
            "slices": {name: _slice_summary(rows) for name, rows in slices.items()},
        }
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary
