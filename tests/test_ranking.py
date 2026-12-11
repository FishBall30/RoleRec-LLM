"""Small, actual CPU training tests; no network or MovieLens full run."""
from dataclasses import FrozenInstanceError, replace
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from rolerec.data import Rating
from rolerec.ranking import RankerConfig, RankerTrainer, load_config, load_ranker


def event(user, item, rating, timestamp):
    return Rating(f"{user}:{item}:{timestamp}", user, item, rating, timestamp)


def features():
    return {item: [float(i == item - 1) for i in range(384)] for item in range(1, 7)}


def events():
    return (event(1, 1, 5, 1), event(1, 2, 4, 2), event(1, 3, 1, 2),
            event(1, 1, 2, 3), event(2, 3, 1, 1), event(2, 4, 5, 2),
            event(3, 2, 2, 1))


def config(**changes):
    return replace(RankerConfig(embedding_dim=4, hidden_dim=8, attention_hidden=4,
                               max_history=3, batch_size=4, epochs=3, score_batch_size=3), **changes)


def trainer(kind="mlp", **changes):
    return RankerTrainer(events(), features(), config(**changes), model_kind=kind)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def rehash(value, parameters=False):
    if parameters:
        digest = hashlib.sha256()
        for name, entry in sorted(value["state_dict"].items()):
            digest.update(canonical([name, entry["shape"], "float32"]))
            digest.update(struct.pack(f"<{len(entry['values'])}f", *entry["values"]))
        value["parameter_hash"] = digest.hexdigest()
    value["checkpoint_sha256"] = hashlib.sha256(canonical(
        {key: item for key, item in value.items() if key != "checkpoint_sha256"})).hexdigest()


class RankingTests(unittest.TestCase):
    def assertScoresClose(self, first, second):
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            self.assertAlmostEqual(a, b, places=6)

    def test_config_is_frozen_and_rejects_types_ranges_and_allocation(self):
        with self.assertRaises(FrozenInstanceError):
            config().epochs = 2
        for change in ({"epochs": True}, {"embedding_dim": 0}, {"lr": float("nan")},
                       {"lr": 0}, {"lr": True}, {"weight_decay": -1}, {"seed": -1},
                       {"score_batch_size": 4097}, {"max_history": 257},
                       {"batch_size": 4096, "max_history": 256}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                config(**change)

    def test_config_json_rejects_duplicates_unknown_fields_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for text in ('{"epochs":1,"epochs":2}', '{"foreign":1}', '{"lr":NaN}', '[]'):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaises(ValueError):
                    load_config(path)
            path.write_text('{"epochs":2}', encoding="utf-8")
            self.assertEqual(load_config(path).epochs, 2)

    def test_all_observed_ids_but_only_positive_history(self):
        model = trainer()
        self.assertEqual(model.user_ids, (1, 2, 3))
        self.assertEqual(model.item_ids, (1, 2, 3, 4))
        self.assertEqual(model.history.frozen(3), ())  # low-rating-only user is known
        self.assertIn(3, model.user_to_index)
        self.assertNotIn(5, model.item_to_index)  # cold content is not a train ID
        self.assertEqual(model.metadata()["negative_train_events"], 4)

    def test_training_passes_strict_prefix_for_every_observed_event(self):
        model = trainer("din")
        seen = []
        original = model.history.prefix
        def prefix(user, timestamp):
            result = original(user, timestamp)
            seen.append((user, timestamp, result))
            return result
        with patch.object(model.history, "prefix", side_effect=prefix):
            stats = model.train_epoch()
        self.assertEqual(len(seen), len(events()))
        self.assertIn((1, 2, (1,)), seen)  # item 2 at the same second cannot enter
        self.assertIn((1, 3, (1, 2)), seen)
        self.assertEqual(stats["observed_events"], 7)
        self.assertEqual(stats["positive_events"], 3)
        self.assertEqual(stats["negative_events"], 4)
        self.assertEqual(stats["empty_prefix_histories"], 4)

    def test_train_has_actual_gradient_and_updates_both_arms(self):
        for kind in ("mlp", "din"):
            with self.subTest(kind=kind):
                model = trainer(kind)
                content = model._features.clone()
                before = model.parameter_hash()
                stats = model.train_epoch()
                self.assertNotEqual(before, model.parameter_hash())
                self.assertEqual(stats["parameter_hash_before"], before)
                self.assertGreater(stats["max_abs_gradient"], 0)
                self.assertTrue(math.isfinite(stats["loss"]))
                self.assertEqual(stats["updates"], 2)
                self.assertTrue(torch.equal(content, model._features))
                self.assertFalse(model._features.requires_grad)

    def test_repeated_small_training_learns_observed_labels(self):
        rows = tuple(event(1, item, 5 if item == 1 else 1, timestamp)
                     for timestamp in range(1, 9) for item in (1, 2))
        for kind in ("mlp", "din"):
            model = RankerTrainer(rows, features(), config(epochs=20, lr=.03, batch_size=16), model_kind=kind)
            losses = [model.train_epoch()["loss"] for _ in range(20)]
            self.assertLess(losses[-1], losses[0] * .6)
            scores = model.score(1, [1, 2])
            self.assertGreater(scores[0], scores[1])

    def test_common_initialization_same_and_input_order_deterministic(self):
        first, din = trainer(), trainer("din")
        for name, tensor in first.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, din.model.state_dict()[name]), name)
        self.assertGreater(din.metadata()["parameter_count"], first.metadata()["parameter_count"])
        reverse = RankerTrainer(reversed(events()), features(), config())
        self.assertEqual(first.train_events_sha256, reverse.train_events_sha256)
        self.assertEqual(first.train_epoch(), reverse.train_epoch())
        self.assertEqual(first.parameter_hash(), reverse.parameter_hash())

    def test_initialization_does_not_consume_global_torch_rng(self):
        torch.manual_seed(891)
        before = torch.random.get_rng_state().clone()
        trainer("din")
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_padding_unknown_id_stay_zero_after_adamw(self):
        model = trainer("din", weight_decay=.8)
        model.train_epoch()
        for embedding in (model.model.user_embedding, model.model.item_embedding):
            self.assertEqual(int(torch.count_nonzero(embedding.weight[0])), 0)
            self.assertEqual(int(torch.count_nonzero(embedding.weight.grad[0])), 0)
        self.assertEqual(model.history.frozen(999), ())
        self.assertTrue(all(math.isfinite(v) for v in model.score(999, [5, 6])))
        vectors = model._vectors()
        self.assertEqual(int(torch.count_nonzero(vectors[0])), 0)

    def test_masked_mean_and_empty_history_hand_computation(self):
        model = trainer().model
        target = torch.zeros((1, 4))
        history = torch.tensor([[[2., 4., 6., 8.], [4., 6., 8., 10.], [100., 100., 100., 100.]]])
        self.assertTrue(torch.equal(model.interest(target, history, torch.tensor([[True, True, False]])),
                                    torch.tensor([[3., 5., 7., 9.]])))
        self.assertTrue(torch.equal(model.interest(target, history, torch.zeros((1, 3), dtype=torch.bool)),
                                    torch.zeros((1, 4))))

    def test_din_weights_are_unnormalized_and_padding_masked(self):
        model = trainer("din").model
        with torch.no_grad():
            for parameter in model.attention.parameters():
                parameter.zero_()
            model.attention[-1].bias.fill_(2.)
        history = torch.tensor([[[1., 2., 3., 4.], [5., 6., 7., 8.], [999., 999., 999., 999.]]])
        actual = model.interest(torch.zeros((1, 4)), history, torch.tensor([[True, True, False]]))
        self.assertTrue(torch.equal(actual, torch.tensor([[12., 16., 20., 24.]])))
        self.assertTrue(torch.equal(model.interest(torch.zeros((1, 4)), history,
                                                  torch.zeros((1, 3), dtype=torch.bool)), torch.zeros((1, 4))))

    def test_din_attention_can_depend_on_target(self):
        model = trainer("din").model
        with torch.no_grad():
            for parameter in model.attention.parameters():
                parameter.zero_()
            model.attention[0].weight[0, 4] = 1.  # first coordinate of target
            model.attention[-1].weight[0, 0] = 1.
        history = torch.ones((1, 1, 4))
        mask = torch.ones((1, 1), dtype=torch.bool)
        self.assertTrue(torch.equal(model.interest(torch.ones((1, 4)), history, mask), torch.ones((1, 4))))
        self.assertTrue(torch.equal(model.interest(torch.ones((1, 4)) * 3, history, mask), torch.ones((1, 4)) * 3))

    def test_scoring_uses_frozen_history_and_no_prefix_or_labels(self):
        model = trainer()
        with patch.object(model.history, "prefix", side_effect=AssertionError("evaluation cannot request a prefix")):
            scores = model.score_pairs([1, 3, 999, 1], [5, 6, 5, 5])
        self.assertEqual(scores[0], scores[3])
        self.assertScoresClose(scores[:1], model.score(1, [5]))
        self.assertEqual(model.score_pairs([], []), [])

    def test_candidate_order_subset_and_chunk_invariance(self):
        for kind in ("mlp", "din"):
            model = trainer(kind, score_batch_size=1)
            bigger = trainer(kind, score_batch_size=6)
            expected = model.score(1, [1, 2, 3, 4, 5, 6])
            self.assertScoresClose(expected, bigger.score(1, [1, 2, 3, 4, 5, 6]))
            self.assertScoresClose([expected[5], expected[1]], model.score(1, [6, 2]))
            self.assertScoresClose([expected[0]], model.score(1, [1]))

    def test_training_invalidates_item_cache(self):
        model = trainer("din")
        before = model.score(1, [1, 2, 5])
        cached = model._item_vectors
        self.assertIsNotNone(cached)
        model.train_epoch()
        self.assertIsNone(model._item_vectors)
        after = model.score(1, [1, 2, 5])
        self.assertIsNot(cached, model._item_vectors)
        self.assertNotEqual(before, after)
        model._clear_cache()
        self.assertEqual(after, model.score(1, [1, 2, 5]))

    def test_cold_features_cannot_change_training_gradients(self):
        changed = features()
        changed[5] = changed[6]
        first = trainer("din")
        second = RankerTrainer(events(), changed, config(), model_kind="din")
        self.assertNotEqual(first.item_features_sha256, second.item_features_sha256)
        self.assertEqual(first.train_epoch(), second.train_epoch())
        self.assertEqual(first.parameter_hash(), second.parameter_hash())

    def test_input_mutation_does_not_change_training_or_scoring(self):
        raw_features, raw_events = features(), list(events())
        model = RankerTrainer(raw_events, raw_features, config())
        control = trainer()
        raw_features[1][0] = 0.
        object.__setattr__(raw_events[0], "rating", 1)
        self.assertEqual(model.train_epoch(), control.train_epoch())
        self.assertEqual(model.score(1, [1, 5]), control.score(1, [1, 5]))

    def test_invalid_features_inputs_and_empty_training_rejected(self):
        for mutate in (lambda x: x.pop(1), lambda x: x[1].pop(),
                       lambda x: x[1].__setitem__(0, True), lambda x: x[1].__setitem__(0, float("inf")),
                       lambda x: x[1].__setitem__(0, 0.), lambda x: x.__setitem__(True, x.pop(1))):
            value = features()
            mutate(value)
            with self.assertRaises(ValueError):
                RankerTrainer(events(), value, config())
        for rows in ([], None, [object()], [events()[0], events()[0]]):
            with self.assertRaises(ValueError):
                RankerTrainer(rows, features(), config())
        with self.assertRaises(ValueError):
            trainer("unsupported")

    def test_bad_score_inputs_rejected(self):
        model = trainer()
        for user, items in ((True, [1]), (0, [1]), (1, [True]), (1, [1, 1]),
                            (1, [100]), (1, {1}), (1, [0])):
            with self.assertRaises(ValueError):
                model.score(user, items)
        for users, items in (([1], []), ([True], [1]), ([1], [True]), ([1], [100])):
            with self.assertRaises(ValueError):
                model.score_pairs(users, items)
        self.assertEqual(model.score(1, []), [])

    def test_single_label_training_is_valid_and_epoch_budget_enforced(self):
        model = RankerTrainer([event(1, 1, 1, 1)], features(), config(epochs=1))
        result = model.train_epoch()
        self.assertEqual(result["positive_events"], 0)
        self.assertEqual(result["negative_events"], 1)
        with self.assertRaises(RuntimeError):
            model.train_epoch()

    def test_checkpoint_exact_roundtrip_inference_only_and_no_overwrite(self):
        for kind in ("mlp", "din"):
            model = trainer(kind)
            model.train_epoch()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "checkpoint.json"
                model.save(path)
                original_bytes = path.read_bytes()
                with self.assertRaises(FileExistsError):
                    model.save(path)
                restored = load_ranker(path, events(), features())
                self.assertEqual(model.parameter_hash(), restored.parameter_hash())
                self.assertEqual(model.score_pairs([1, 3, 99], [1, 5, 6]), restored.score_pairs([1, 3, 99], [1, 5, 6]))
                self.assertEqual(restored.completed_epochs, 1)
                self.assertTrue(restored.metadata()["inference_only"])
                with self.assertRaises(RuntimeError):
                    restored.train_epoch()
                self.assertEqual(original_bytes, path.read_bytes())

    def test_checkpoint_requires_identical_training_and_feature_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            trainer().save(path)
            changed_features = features()
            changed_features[5] = changed_features[6]
            changed_events = list(events())
            changed_events[0] = replace(changed_events[0], rating=4)
            for rows, vectors in ((changed_events, features()), (events(), changed_features)):
                with self.assertRaises(ValueError):
                    load_ranker(path, rows, vectors)
            self.assertEqual(load_ranker(path, reversed(events()), features()).parameter_hash(), trainer().parameter_hash())

    def test_checkpoint_config_and_parameter_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            trainer().save(path)
            original = json.loads(path.read_text())
            for mutate in (lambda v: v["config"].__setitem__("lr", .2),
                           lambda v: v["state_dict"]["head.0.bias"]["values"].__setitem__(0, .3)):
                value = copy.deepcopy(original)
                mutate(value)
                path.write_bytes(canonical(value))
                with self.assertRaises(ValueError):
                    load_ranker(path, events(), features())

    def test_checkpoint_shape_boolean_and_zero_row_guards_even_with_rehashed_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            trainer().save(path)
            original = json.loads(path.read_text())
            for mutation in ("shape", "boolean", "zero_row", "vocabulary"):
                value = copy.deepcopy(original)
                if mutation == "shape":
                    value["state_dict"]["head.0.bias"]["shape"] = [True]
                elif mutation == "boolean":
                    value["state_dict"]["head.0.bias"]["values"][0] = True
                elif mutation == "zero_row":
                    value["state_dict"]["user_embedding.weight"]["values"][0] = 1.
                else:
                    value["user_ids"][0] = True
                rehash(value, parameters=(mutation == "zero_row"))
                path.write_bytes(canonical(value))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    load_ranker(path, events(), features())

    def test_nonfinite_live_parameters_fail_without_successful_epoch_or_score(self):
        model = trainer()
        with torch.no_grad():
            model.model.head[-1].bias.fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            model.train_epoch()
        self.assertEqual(model.completed_epochs, 0)
        with self.assertRaises(FloatingPointError):
            model.score(1, [1])


if __name__ == "__main__":
    unittest.main()
