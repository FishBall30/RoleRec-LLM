import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rolerec.data import Rating
from rolerec.multitask import ExtractionLayer, KINDS, MultiTaskTrainer, load_multitask, FusionScorer
from rolerec.multitask_data import derive_targets
from rolerec.multitask_metrics import evaluate_targets
from rolerec.ranking import RankerConfig


def fixture():
    events = [Rating(str(i), 1 + i % 2, 1 + i % 3, 5 if i % 3 else 2, i * 10)
              for i in range(10)]
    features = {i: [float(j == i) for j in range(384)] for i in range(1, 5)}
    config = RankerConfig(embedding_dim=4, hidden_dim=8, attention_hidden=4,
                          max_history=4, batch_size=4, epochs=2, seed=7, score_batch_size=2)
    return events, features, config


class MultiTaskTests(unittest.TestCase):
    def test_actual_updates_roundtrip_and_determinism_all_architectures(self):
        events, features, config = fixture()
        original = copy.deepcopy(features)
        with tempfile.TemporaryDirectory() as directory:
            for kind in KINDS:
                with self.subTest(kind=kind):
                    trainer = MultiTaskTrainer(events, features, config, kind=kind, observation_end=200, horizon=30)
                    before = trainer.parameter_hash()
                    stats = trainer.train_epoch()
                    self.assertNotEqual(before, trainer.parameter_hash())
                    self.assertEqual(stats["task_event_counts"], [10, 10])
                    self.assertEqual(stats["updates"], 3)
                    self.assertEqual(trainer.score(1, [1, 4]), [x[0] for x in trainer.score_tasks(1, [1, 4])])
                    self.assertTrue(all(0 <= v <= 1 for v in FusionScorer(trainer).score(1, [1, 4])))
                    path = Path(directory) / (kind + ".json")
                    trainer.save(path)
                    restored = load_multitask(path, events, features)
                    self.assertEqual(restored.score_tasks(90, [1, 4]), trainer.score_tasks(90, [1, 4]))
                    with self.assertRaises(RuntimeError):
                        restored.train_epoch()
                    with self.assertRaises(FileExistsError):
                        trainer.save(path)
                    second = MultiTaskTrainer(events, features, config, kind=kind, observation_end=200, horizon=30)
                    second.train_epoch()
                    self.assertEqual(second.parameter_hash(), trainer.parameter_hash())
                    self.assertEqual(torch.count_nonzero(trainer.model.user_embedding.weight[0]), 0)
                    self.assertEqual(torch.count_nonzero(trainer.model.item_embedding.weight[0]), 0)
        self.assertEqual(features, original)

    def test_ple_routes_exclude_other_private_experts_at_same_layer(self):
        torch.manual_seed(9)
        layer = ExtractionLayer(3, 4, final=False)
        x = [torch.randn(2, 3, requires_grad=True) for _ in range(3)]
        outputs = layer(x)
        outputs[0].sum().backward()
        self.assertIsNone(x[1].grad)
        self.assertIsNotNone(x[0].grad)
        self.assertIsNotNone(x[2].grad)
        self.assertTrue(all(p.grad is None for p in layer.experts[1].parameters()))
        # Shared intermediate stream can receive both task streams.
        layer.zero_grad(set_to_none=True)
        layer(x)[2].sum().backward()
        self.assertTrue(any(p.grad is not None for p in layer.experts[1].parameters()))

    def test_padding_history_and_permutation(self):
        events, features, config = fixture()
        for kind in KINDS:
            trainer = MultiTaskTrainer(events, features, config, kind=kind, observation_end=200, horizon=30)
            trainer.model.eval()
            target = torch.randn(2, 4)
            history = torch.randn(2, 3, 4)
            mask = torch.tensor([[True, True, False], [False, False, False]])
            first = trainer.model.interest(target, history, mask)
            second = trainer.model.interest(target, history[:, [2, 0, 1]], mask[:, [2, 0, 1]])
            self.assertTrue(torch.allclose(first, second, atol=1e-7))
            self.assertEqual(torch.count_nonzero(first[1]), 0)

    def test_scores_reject_missing_duplicate_and_invalid_ids(self):
        events, features, config = fixture()
        trainer = MultiTaskTrainer(events, features, config, kind="din_ple", observation_end=200, horizon=30)
        for values in ([1, 1], [1000], [True]):
            with self.assertRaises(ValueError):
                trainer.score_tasks(1, values)
        self.assertEqual(trainer.score_tasks(1, []), [])
        self.assertEqual(trainer.score_pairs_tasks([2, 1, 2], [3, 4, 3])[0], trainer.score_tasks(2, [3])[0])
        with self.assertRaises(ValueError):
            trainer.score_pairs_tasks([1], [])

    def test_checkpoint_corruption_and_input_binding(self):
        events, features, config = fixture()
        trainer = MultiTaskTrainer(events, features, config, kind="deepfm", observation_end=200, horizon=30)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            trainer.save(path)
            with self.assertRaises(ValueError):
                load_multitask(path, events[:-1], features)
            changed = copy.deepcopy(features)
            changed[1], changed[2] = changed[2], changed[1]
            with self.assertRaises(ValueError):
                load_multitask(path, events, changed)
            data = json.loads(path.read_text())
            data["completed_epochs"] = 1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_multitask(path, events, features)

    def test_censoring_denominator_metrics_and_save_exclusive(self):
        events, _, _ = fixture()
        rows, audit = derive_targets(events, observation_end=100, horizon=30)
        class Oracle:
            def score_pairs_tasks(self, users, items):
                return [[float(r.liked), float(r.returned or 0)] for r in rows]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            result = evaluate_targets(rows, Oracle(), [3], output)
            self.assertEqual(result["liked"]["all"]["metrics"]["auc"], 1.0)
            self.assertEqual(result["return_7d"]["all"]["right_censored"], audit["right_censored"])
            self.assertEqual(result["return_7d"]["all"]["count"], audit["return_eligible"])
            with self.assertRaises(FileExistsError):
                evaluate_targets(rows, Oracle(), [], output)


if __name__ == "__main__":
    unittest.main()
