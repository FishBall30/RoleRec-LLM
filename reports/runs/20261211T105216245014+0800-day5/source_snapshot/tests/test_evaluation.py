"""Hand-checkable ranking cases and train-only popularity protocol checks."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rolerec.data import Rating  # noqa: E402
from rolerec.evaluation import binary_ranking_metrics, evaluate_popularity  # noqa: E402
from rolerec.split import Split, SplitConfig  # noqa: E402


def fixture() -> tuple[Split, dict[int, None], SplitConfig]:
    config = SplitConfig(
        train_end=10, val_end=20, positive_threshold=4, seed=7,
        val_cold_count=1, test_cold_count=1, ks=(1, 2, 10),
    )
    split = Split(
        train=(
            Rating("train-1", 1, 1, 5, 1),
            Rating("train-2", 2, 2, 5, 2),
            Rating("train-3", 3, 2, 4, 3),
            Rating("train-low", 1, 3, 2, 4),
        ),
        val=(
            Rating("v1", 1, 2, 5, 10),
            Rating("v2-seen-target", 1, 1, 4, 11),
            Rating("v3-cold-new-user", 4, 4, 5, 12),
            Rating("v4-low", 4, 6, 2, 13),
        ),
        test=(
            Rating("t1-cold-existing", 2, 5, 5, 20),
            Rating("t2-natural-unseen", 5, 6, 5, 21),
        ),
        val_cold_ids=(4,), test_cold_ids=(5,), excluded={},
    )
    return split, {item: None for item in range(1, 7)}, config


def predictions(directory: Path, phase: str) -> dict[str, dict]:
    return {
        row["event_id"]: row
        for row in (
            json.loads(line)
            for line in (directory / f"predictions.{phase}.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }


class RankingMetricTests(unittest.TestCase):
    def test_recall_and_ndcg_match_hand_calculation(self) -> None:
        metrics = binary_ranking_metrics([30, 10, 40, 20], [10, 20, 20], [1, 2, 4])
        ideal_two = 1 + 1 / math.log2(3)
        self.assertEqual(metrics["recall@1"], 0)
        self.assertEqual(metrics["ndcg@1"], 0)
        self.assertEqual(metrics["recall@2"], 0.5)
        self.assertAlmostEqual(metrics["ndcg@2"], (1 / math.log2(3)) / ideal_two)
        self.assertEqual(metrics["recall@4"], 1)
        self.assertAlmostEqual(metrics["ndcg@4"], (1 / math.log2(3) + 1 / math.log2(5)) / ideal_two)

    def test_empty_ranking_and_missing_target_score_zero(self) -> None:
        self.assertEqual(binary_ranking_metrics([], [1], [2]), {"recall@2": 0, "ndcg@2": 0})
        self.assertEqual(binary_ranking_metrics([1, 2], [99], [2]), {"recall@2": 0, "ndcg@2": 0})

    def test_invalid_cutoffs_duplicate_rank_and_empty_positives_are_rejected(self) -> None:
        for ks in ([], [True], [0], [-1], [1, 1], [1.0]):
            with self.subTest(ks=ks), self.assertRaises(ValueError):
                binary_ranking_metrics([1, 2], [1], ks)
        with self.assertRaises(ValueError):
            binary_ranking_metrics([1, 2, 2], [1], [1])
        with self.assertRaises(ValueError):
            binary_ranking_metrics([1, 2], [], [1])


class PopularityEvaluationTests(unittest.TestCase):
    def test_ranks_ties_seen_target_cold_users_and_macro_average(self) -> None:
        split, catalog, config = fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new" / "evaluation"
            summary = evaluate_popularity(split, catalog, config, output)
            val = predictions(output, "val")
            test = predictions(output, "test")
            saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary, saved)
        self.assertEqual(summary["training"]["positive_event_count"], 3)
        self.assertEqual(summary["training"]["rating_event_count"], 4)
        self.assertEqual(val["v1"]["top_k"], [2, 4, 6])
        self.assertEqual(val["v1"]["candidate_count"], 3)
        self.assertEqual(val["v2-seen-target"]["top_k"], [2, 1, 4, 6])
        self.assertEqual(val["v2-seen-target"]["target_rank"], 2)
        self.assertNotIn(3, val["v2-seen-target"]["top_k"])  # Low training rating is still seen.
        cold = val["v3-cold-new-user"]
        self.assertEqual(cold["top_k"], [2, 1, 3, 4, 6])  # Zero-score ties use numeric ID.
        self.assertEqual(cold["target_popularity"], 0)
        self.assertEqual(cold["target_rank"], 4)
        self.assertEqual(cold["metrics"]["recall@2"], 0)
        self.assertEqual((cold["item_slice"], cold["user_slice"]), ("cold_item", "new_user"))
        self.assertNotIn("v4-low", val)
        for row in val.values():
            self.assertNotIn(5, row["top_k"])
        for row in test.values():
            self.assertNotIn(4, row["top_k"])
        self.assertEqual(test["t1-cold-existing"]["target_popularity"], 0)
        self.assertEqual(test["t1-cold-existing"]["top_k"], [1, 3, 5, 6])
        self.assertEqual(test["t2-natural-unseen"]["item_slice"], "warm_item")
        self.assertEqual(test["t2-natural-unseen"]["user_slice"], "new_user")
        phase = summary["phases"]["val"]
        self.assertEqual(phase["query_count"], 3)
        self.assertEqual(phase["heldout_low_rating_count"], 1)
        self.assertEqual(phase["coverage"]["evaluated_user_count"], 2)
        self.assertEqual(phase["candidate_count"], {"min": 3, "max": 5})
        self.assertAlmostEqual(phase["slices"]["all"]["metrics"]["recall@2"], 2 / 3)
        self.assertAlmostEqual(phase["slices"]["all"]["metrics"]["ndcg@2"], (1 + 1 / math.log2(3)) / 3)
        self.assertEqual(phase["slices"]["cold_item/new_user"]["count"], 1)
        self.assertIsNone(phase["slices"]["cold_item/existing_user"]["metrics"]["recall@2"])
        self.assertEqual(phase["slices"]["cold_item/existing_user"]["excluded_reason"], "no_eligible_queries_in_slice")

    def test_heldout_frequency_does_not_change_training_scores_or_existing_ranks(self) -> None:
        split, catalog, config = fixture()
        extra = tuple(Rating(f"future-{i}", 9, 6, 5, 22 + i) for i in range(8))
        changed = replace(split, test=split.test + extra)
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            original = evaluate_popularity(split, catalog, config, first)
            updated = evaluate_popularity(changed, catalog, config, second)
            self.assertEqual(original["training"], updated["training"])
            self.assertEqual(predictions(first, "val"), predictions(second, "val"))
            a, b = predictions(first, "test"), predictions(second, "test")
            for event_id in a:
                self.assertEqual(a[event_id], b[event_id])

    def test_phase_without_queries_has_null_metrics_and_empty_prediction_file(self) -> None:
        split, catalog, config = fixture()
        split = replace(split, val=(Rating("low-only", 7, 6, 1, 11),), test=())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            summary = evaluate_popularity(split, catalog, config, output)
            self.assertEqual((output / "predictions.val.jsonl").read_text(encoding="utf-8"), "")
            self.assertEqual((output / "predictions.test.jsonl").read_text(encoding="utf-8"), "")
        for phase in ("val", "test"):
            result = summary["phases"][phase]
            self.assertEqual(result["query_count"], 0)
            self.assertEqual(result["candidate_count"], {"min": None, "max": None})
            self.assertIsNotNone(result["excluded_reason"])
            self.assertTrue(all(value is None for value in result["slices"]["all"]["metrics"].values()))
        self.assertEqual(summary["phases"]["val"]["coverage"]["evaluated_user_fraction"], 0)
        self.assertIsNone(summary["phases"]["test"]["coverage"]["evaluated_user_fraction"])

    def test_existing_output_is_rejected_without_modification(self) -> None:
        split, catalog, config = fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            output.mkdir()
            sentinel = output / "previous-result.txt"
            sentinel.write_text("keep previous evidence", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                evaluate_popularity(split, catalog, config, output)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep previous evidence")
            self.assertEqual(list(output.iterdir()), [sentinel])

    def test_leaked_cold_training_interaction_is_rejected(self) -> None:
        split, catalog, config = fixture()
        split = replace(split, train=split.train + (Rating("leaked", 1, 4, 5, 5),))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "cold item interaction leaked"):
                evaluate_popularity(split, catalog, config, Path(directory) / "bad")


if __name__ == "__main__":
    unittest.main()
