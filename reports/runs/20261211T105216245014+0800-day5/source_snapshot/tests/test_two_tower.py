"""Small real CPU learning, hand-calculated masks and strict JSON checkpoints."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.nn import functional as F
from rolerec.data import Rating
from rolerec.two_tower import TrainConfig, Trainer, in_batch_mask, load, load_train_config


def toy():
    return [Rating(f"{user}:{user}:{repeat}", user, user, 5, repeat)
            for user in range(1, 5) for repeat in (1, 2)]


def small_config(**overrides):
    settings = {"dim": 8, "hidden_dim": 16, "batch_size": 8, "epochs": 30,
                "lr": 0.02, "weight_decay": 0.0, "temperature": 0.2, "seed": 7}
    settings.update(overrides)
    return TrainConfig(**settings)


class TwoTowerLearningTests(unittest.TestCase):
    def test_real_learning_reduces_loss_and_retrieves_personal_positive(self):
        trainer = Trainer(toy(), 4, small_config())
        initial_hash = trainer.parameter_hash()
        cached_before = trainer.score(1, [1, 2, 3, 4])
        history = [trainer.train_epoch() for _ in range(trainer.config.epochs)]
        self.assertLess(history[-1]["loss"], history[0]["loss"] * 0.5)
        self.assertNotEqual(initial_hash, trainer.parameter_hash())
        self.assertTrue(all(row["updates"] == 1 for row in history))
        self.assertNotEqual(cached_before, trainer.score(1, [1, 2, 3, 4]))
        for user in range(1, 5):
            scores = trainer.score(user, [1, 2, 3, 4])
            self.assertEqual(max(range(4), key=scores.__getitem__) + 1, user)
            self.assertTrue(all(math.isfinite(x) and -1 <= x <= 1 for x in scores))
        json.dumps(history, allow_nan=False)
        json.dumps(trainer.metadata(), allow_nan=False)

    def test_mask_removes_other_known_positives_and_duplicate_target_columns(self):
        positive = torch.tensor([[True, True, False], [False, True, True]], dtype=torch.bool)
        users, items = torch.tensor([0, 1, 0]), torch.tensor([0, 1, 0])
        mask = in_batch_mask(positive, users, items)
        self.assertEqual(mask.tolist(), [[False, True, True], [False, False, False], [True, True, False]])
        # Rows 0/2 have only their positive: CE=0. Row 1 has three equal
        # logits: CE=ln(3). The event-mean loss is therefore ln(3)/3.
        logits = torch.zeros((3, 3)).masked_fill(mask, float("-inf"))
        loss = F.cross_entropy(logits, torch.arange(3))
        self.assertAlmostEqual(float(loss), math.log(3) / 3, places=6)

    def test_known_positive_items_outside_batch_are_still_masked(self):
        events = [Rating("a", 1, 10, 5, 1), Rating("b", 1, 20, 5, 2), Rating("c", 2, 20, 5, 3)]
        trainer = Trainer(events, 4, small_config())
        mask = in_batch_mask(trainer._positive_matrix, torch.tensor([0, 1]), torch.tensor([0, 1]))
        self.assertEqual(mask.tolist(), [[False, True], [False, False]])

    def test_deterministic_retraining_and_input_permutation(self):
        config = small_config(epochs=3)
        first = Trainer(toy(), 4, config)
        first_initial = first.parameter_hash()
        first_history = [first.train_epoch() for _ in range(3)]
        second = Trainer(list(reversed(toy())), 4, config)
        self.assertEqual(first_initial, second.parameter_hash())
        second_history = [second.train_epoch() for _ in range(3)]
        self.assertEqual(first_history, second_history)
        self.assertEqual(first.parameter_hash(), second.parameter_hash())
        self.assertEqual(first.score(3, [4, 3, 2, 1]), second.score(3, [4, 3, 2, 1]))
        self.assertEqual(torch.get_num_threads(), 1)

    def test_zero_negative_batches_are_not_weight_decay_updates(self):
        events = [Rating("a", 1, 1, 5, 1), Rating("b", 1, 1, 5, 2)]
        trainer = Trainer(events, 4, small_config(weight_decay=0.5))
        before = trainer.parameter_hash()
        stats = trainer.train_epoch()
        self.assertEqual(stats["updates"], 0)
        self.assertEqual(stats["skipped_batches"], 1)
        self.assertEqual(stats["rows_without_negatives"], 2)
        self.assertEqual(stats["masked_negative_pairs"], 2)
        self.assertEqual(stats["unmasked_negative_pairs"], 0)
        self.assertEqual(stats["loss"], 0.0)
        self.assertEqual(before, trainer.parameter_hash())

    def test_only_positive_train_ids_get_embeddings_and_cold_fallback_is_frequency(self):
        events = toy() + [Rating("low-user", 99, 88, 1, 3), Rating("low-item", 1, 88, 2, 4),
                          Rating("extra-positive", 2, 2, 4, 5)]
        trainer = Trainer(events, 4, small_config())
        self.assertEqual(trainer.user_ids, [1, 2, 3, 4])
        self.assertEqual(trainer.item_ids, [1, 2, 3, 4])
        self.assertEqual(trainer.score(99, [2, 88, 1, 777]), [3.0, 0.0, 2.0, 0.0])
        self.assertEqual(trainer.score(1000, [2, 88, 1, 777]), [3.0, 0.0, 2.0, 0.0])
        self.assertEqual(trainer.score(1, [88, 777]), [-2.0, -2.0])
        scores = trainer.score(1, [2, 88, 2])
        self.assertEqual(scores[0], scores[2])
        self.assertGreaterEqual(scores[0], -1)
        self.assertEqual(trainer.score(1, []), [])

    def test_finite_parameter_and_gradient_failures_raise(self):
        trainer = Trainer(toy(), 4, small_config())
        with torch.no_grad():
            next(trainer.model.parameters()).view(-1)[0] = float("nan")
        with self.assertRaises(FloatingPointError):
            trainer.train_epoch()
        healthy = Trainer(toy(), 4, small_config())
        handle = next(healthy.model.parameters()).register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        try:
            with self.assertRaises(FloatingPointError):
                healthy.train_epoch()
        finally:
            handle.remove()

    def test_epoch_budget_and_train_input_contract(self):
        trainer = Trainer(toy(), 4, small_config(epochs=1))
        trainer.train_epoch()
        with self.assertRaises(RuntimeError):
            trainer.train_epoch()
        for events in ([], [Rating("low", 1, 1, 1, 1)], [toy()[0], toy()[0]], [{"user_id": 1}]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                Trainer(events, 4, small_config())
        with self.assertRaises(ValueError):
            Trainer(toy(), True, small_config())
        for user, items in ((True, [1]), (1, [True]), (1, [0]), (1, "1")):
            with self.subTest(user=user, items=items), self.assertRaises(ValueError):
                trainer.score(user, items)


class TwoTowerCheckpointTests(unittest.TestCase):
    def test_safe_json_round_trip_without_pickle_and_inference_only(self):
        trainer = Trainer(toy(), 4, small_config(epochs=2))
        trainer.train_epoch()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            with patch.object(torch, "save", side_effect=AssertionError("pickle save forbidden")), \
                    patch.object(torch, "load", side_effect=AssertionError("pickle load forbidden")):
                trainer.save(path)
                restored = load(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["format"], "rolerec_two_tower_json")
            self.assertEqual(restored.parameter_hash(), trainer.parameter_hash())
            for user in (1, 2, 99):
                self.assertEqual(restored.score(user, [4, 1, 99, 2]), trainer.score(user, [4, 1, 99, 2]))
            self.assertEqual(restored.metadata()["positive_events"], len(toy()))
            with self.assertRaises(RuntimeError):
                restored.train_epoch()
            with self.assertRaises(FileExistsError):
                trainer.save(path)

    def test_checkpoint_rejects_shapes_vocab_nonfinite_hash_and_count_tampering(self):
        trainer = Trainer(toy(), 4, small_config())
        with tempfile.TemporaryDirectory() as temporary:
            source, bad = Path(temporary) / "source.json", Path(temporary) / "bad.json"
            trainer.save(source)
            original = json.loads(source.read_text(encoding="utf-8"))
            name = next(iter(original["state_dict"]))
            mutations = {
                "shape": lambda c: c["state_dict"][name].__setitem__("shape", [999]),
                "shape_bool": lambda c: c["state_dict"][name]["shape"].__setitem__(0, True),
                "nonfinite": lambda c: c["state_dict"][name]["values"].__setitem__(0, float("inf")),
                "tensor_bool": lambda c: c["state_dict"][name]["values"].__setitem__(0, True),
                "vocab_duplicate": lambda c: c["user_ids"].__setitem__(1, c["user_ids"][0]),
                "vocab_bool": lambda c: c["item_ids"].__setitem__(0, True),
                "bad_hash": lambda c: c.__setitem__("parameter_hash", "0" * 64),
                "bad_frequency": lambda c: c["positive_counts"].__setitem__(0, 99),
                "unexpected_tensor": lambda c: c["state_dict"].__setitem__("extra", {}),
                "missing_config": lambda c: c["config"].pop("lr"),
                "unexpected_field": lambda c: c.__setitem__("pickled_python", "not accepted"),
            }
            for kind, mutate in mutations.items():
                with self.subTest(kind=kind):
                    candidate = deepcopy(original)
                    mutate(candidate)
                    bad.write_text(json.dumps(candidate), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load(bad)
            bad.write_text(source.read_text(encoding="utf-8").replace('"schema_version":1', '"schema_version":1,"schema_version":1'), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(bad)

    def test_config_defaults_and_invalid_types_are_explicit(self):
        for overrides in ({"dim": True}, {"batch_size": 0}, {"epochs": 101}, {"lr": 0},
                          {"weight_decay": -1}, {"temperature": float("nan")}, {"seed": -1}, {"lr": 10**1000}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                TrainConfig(**overrides)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.json"
            path.write_text(json.dumps({"epochs": 2}), encoding="utf-8")
            self.assertEqual(load_train_config(path).epochs, 2)
            self.assertEqual(load_train_config(path).dim, 32)
            for raw in ('{"unknown":1}', '{"epochs":2,"epochs":3}', '{"lr":NaN}', '[]'):
                path.write_text(raw, encoding="utf-8")
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    load_train_config(path)


if __name__ == "__main__":
    unittest.main()
