"""Observed two-target metrics, retaining censored and single-class denominators."""
import json
from pathlib import Path

from .ranking_metrics import _slice_summary


def evaluate_targets(targets, scorer, cold_ids, output_dir=None):
    rows = tuple(targets)
    scores = scorer.score_pairs_tasks([r.event.user_id for r in rows], [r.event.item_id for r in rows])
    if len(scores) != len(rows) or any(type(v) not in (list, tuple) or len(v) != 2 for v in scores):
        raise ValueError("two logits required for every event")
    cold = set(cold_ids)
    summaries = {}
    for task, name in enumerate(("liked", "return_7d")):
        slices = {"all": [], "cold_item": [], "warm_item": []}
        excluded = {k: 0 for k in slices}
        for row, logits in zip(rows, scores):
            label = row.liked if task == 0 else row.returned
            names = ("all", "cold_item" if row.event.item_id in cold else "warm_item")
            for key in names:
                if label is None:
                    excluded[key] += 1
                else:
                    slices[key].append((row.event.user_id, label, logits[task]))
        summaries[name] = {key: dict(_slice_summary(values), right_censored=excluded[key])
                           for key, values in slices.items()}
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        with (output_dir / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row, logits in zip(rows, scores):
                stream.write(json.dumps({"event_id": row.event.event_id, "user_id": row.event.user_id,
                    "item_id": row.event.item_id, "timestamp": row.event.timestamp,
                    "liked": row.liked, "return_7d": row.returned, "logits": logits},
                    ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        (output_dir / "summary.json").write_text(json.dumps(summaries, sort_keys=True, indent=2,
                                                          allow_nan=False) + "\n", encoding="utf-8")
    return summaries
