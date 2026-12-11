"""Independent content-tower contracts using explicit synthetic unit vectors.

These tests execute small real CPU optimizations, not BGE encoding or a full
MovieLens experiment. Real encoder provenance is checked in the recorded run.
"""
from copy import deepcopy
import hashlib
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
from rolerec.data import Rating
from rolerec.two_tower import TrainConfig, Trainer, in_batch_mask
from rolerec.content_two_tower import ContentTrainer, load
import rolerec.content_two_tower as module


def events():
    return [Rating(f"{user}:{user}:{time}", user, user, 5, time)
            for user in range(1, 5) for time in (1, 2)]


def config(**changes):
    values = {"dim": 8, "hidden_dim": 16, "batch_size": 8, "epochs": 20,
              "lr": .02, "weight_decay": 0., "temperature": .2, "seed": 7}
    values.update(changes)
    return TrainConfig(**values)


def features():
    return {1: [1., 0., 0., 0.], 2: [0., 1., 0., 0.], 3: [0., 0., 1., 0.],
            4: [0., 0., 0., 1.], 90: [1., 0., 0., 0.], 91: [0., 1., 0., 0.]}


def metadata():
    return {"schema_version": 1, "source": "synthetic_unit_vectors_not_BGE", "model_frozen": True,
            "encoder": {"dimension": 4}, "feature_sha256": "upstream_hash_has_its_own_definition"}


def trainer(**changes):
    return ContentTrainer(events(), 4, config(**changes), features(), metadata())


class ContentScoringTests(unittest.TestCase):
    def test_hand_set_content_projection_gives_exact_cold_scores(self):
        train = [Rating("one", 1, 1, 5, 1), Rating("two", 2, 2, 5, 1)]
        feat = {1: [0., 1.], 2: [1., 0.], 3: [1., 0.], 4: [0., 1.]}
        model = ContentTrainer(train, 4, config(dim=2, hidden_dim=2), feat, {})
        with torch.no_grad():
            model.model["user"].embedding.weight.copy_(torch.eye(2))
            for position in (0, 2):
                layer = model.model["user"].projection[position]
                layer.weight.copy_(torch.eye(2))
                layer.bias.zero_()
            item = model.model["item"]
            item.embedding.weight.fill_(100.)
            item.projection[0].weight.zero_()
            item.projection[0].weight[:, 2:].copy_(torch.eye(2))
            item.projection[0].bias.zero_()
            item.projection[2].weight.copy_(torch.eye(2))
            item.projection[2].bias.zero_()
        self.assertEqual(model.score(1, [1, 2, 3, 4]), [0., 1., 1., 0.])
        self.assertEqual(model.score(2, [4, 3, 2, 1]), [1., 0., 0., 1.])
        self.assertNotIn(3, model.item_to_index)
        self.assertNotIn(4, model.item_to_index)

    def test_cold_ids_use_literal_zero_id_input_and_never_enter_embedding_table(self):
        model = trainer()
        captured = []
        handle = model.model["item"].projection[0].register_forward_pre_hook(
            lambda layer, args: captured.append(args[0].detach().clone()))
        try:
            model.score(1, [90, 91])
        finally:
            handle.remove()
        combined = captured[0]
        self.assertEqual(model.item_ids, [1, 2, 3, 4])
        self.assertEqual(model.model["item"].embedding.num_embeddings, 4)
        for item in (90, 91):
            row = model._catalog_index[item]
            self.assertEqual(combined[row, :model.config.dim].tolist(), [0.] * model.config.dim)
            self.assertEqual(combined[row, model.config.dim:].tolist(), features()[item])

    def test_unknown_and_low_rating_only_users_keep_train_popularity_fallback(self):
        train = events() + [Rating("low", 99, 90, 1, 3), Rating("extra", 2, 2, 4, 4)]
        model = ContentTrainer(train, 4, config(), features(), metadata())
        for user in (99, 1000):
            self.assertEqual(model.score(user, [2, 90, 1, 91]), [3., 0., 2., 0.])
        self.assertNotIn(99, model.user_to_index)
        self.assertNotIn(90, model.item_to_index)
        self.assertTrue(all(-1 <= x <= 1 and math.isfinite(x) for x in model.score(1, [90, 91])))

    def test_candidate_order_cache_user_switch_and_empty_list(self):
        model = trainer()
        ids = [1, 2, 3, 4, 90, 91]
        first = model.score(1, ids)
        self.assertEqual(model.score(1, list(reversed(ids))), list(reversed(first)))
        model.score(2, ids)
        self.assertEqual(model.score(1, ids), first)
        self.assertEqual(model.score(1, []), [])
        self.assertEqual(model.score(999, []), [])

    def test_missing_or_duplicate_candidates_and_invalid_ids_are_rejected(self):
        model = trainer()
        for user, ids in ((1, [777]), (999, [777]), (1, [1, 1]), (True, [1]),
                          (0, [1]), (1, [True]), (1, [0]), (1, [1.]), (1, "1")):
            with self.subTest(user=user, ids=ids), self.assertRaises(ValueError):
                model.score(user, ids)
        with patch.object(module, "MAX_VOCAB", 2), self.assertRaises(ValueError):
            model.score(1, [1, 2, 3])


class ContentLearningTests(unittest.TestCase):
    def test_real_cpu_learning_changes_parameters_and_reduces_small_fixture_loss(self):
        model = trainer()
        before = model.parameter_hash()
        features_before = model._feature_matrix.clone()
        train_features_before = model.model["item"].training_features.clone()
        scores_before = model.score(1, [1, 2, 3, 4, 90])
        history = [model.train_epoch() for _ in range(model.config.epochs)]
        self.assertLess(history[-1]["loss"], history[0]["loss"] * .5)
        self.assertNotEqual(before, model.parameter_hash())
        self.assertNotEqual(scores_before, model.score(1, [1, 2, 3, 4, 90]))
        self.assertTrue(all(row["updates"] == 1 and row["positive_events"] == len(events()) for row in history))
        for user in range(1, 5):
            scores = model.score(user, [1, 2, 3, 4])
            self.assertEqual(max(range(4), key=scores.__getitem__) + 1, user)
        self.assertTrue(torch.equal(features_before, model._feature_matrix))
        self.assertTrue(torch.equal(train_features_before, model.model["item"].training_features))
        self.assertFalse(model.model["item"].training_features.requires_grad)
        self.assertIsNone(model.model["item"].training_features.grad)
        parameter_ids = {id(p) for group in model._optimizer.param_groups for p in group["params"]}
        self.assertNotIn(id(model.model["item"].training_features), parameter_ids)
        self.assertNotIn("item.training_features", model.model.state_dict())

    def test_cold_metadata_changes_cannot_change_train_gradients_or_parameters(self):
        altered = features()
        altered[90], altered[91] = altered[91], altered[90]
        first = ContentTrainer(events(), 4, config(epochs=3), features(), metadata())
        second = ContentTrainer(list(reversed(events())), 4, config(epochs=3), altered, {"different": "provenance only"})
        self.assertEqual(first.parameter_hash(), second.parameter_hash())
        self.assertNotEqual(first.item_features_sha256, second.item_features_sha256)
        self.assertNotEqual(first.feature_metadata_sha256, second.feature_metadata_sha256)
        for _ in range(3):
            self.assertEqual(first.train_epoch(), second.train_epoch())
        self.assertEqual(first.parameter_hash(), second.parameter_hash())
        self.assertEqual(first.score(2, [1, 2, 3, 4]), second.score(2, [1, 2, 3, 4]))

    def test_deterministic_rebuild_feature_order_and_global_rng_preservation(self):
        state = torch.random.get_rng_state().clone()
        one = trainer(epochs=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        two = ContentTrainer(list(reversed(events())), 4, config(epochs=2), dict(reversed(list(features().items()))), metadata())
        self.assertEqual(one.parameter_hash(), two.parameter_hash())
        self.assertEqual(one.item_features_sha256, two.item_features_sha256)
        for _ in range(2):
            self.assertEqual(one.train_epoch(), two.train_epoch())
        self.assertEqual(one.score(1, [4, 2, 90]), two.score(1, [4, 2, 90]))

    def test_original_user_tower_and_train_id_initialization_are_preserved(self):
        old = Trainer(events(), 4, config())
        content = trainer()
        for name, tensor in old.model["user"].state_dict().items():
            self.assertTrue(torch.equal(tensor, content.model["user"].state_dict()[name]))
        self.assertTrue(torch.equal(old.model["item"].embedding.weight, content.model["item"].embedding.weight))
        self.assertTrue(torch.equal(old._train_pairs, content._train_pairs))
        self.assertTrue(torch.equal(old._positive_matrix, content._positive_matrix))

    def test_in_batch_known_positive_mask_is_inherited_and_hand_checked(self):
        train = [Rating("a", 1, 1, 5, 1), Rating("b", 1, 2, 5, 2), Rating("c", 2, 2, 5, 3)]
        model = ContentTrainer(train, 4, config(), features(), metadata())
        mask = in_batch_mask(model._positive_matrix, torch.tensor([0, 1, 0]), torch.tensor([0, 1, 0]))
        self.assertEqual(mask.tolist(), [[False, True, True], [False, False, False], [True, True, False]])

    def test_batches_without_negatives_do_not_count_weight_decay_as_learning(self):
        train = [Rating("a", 1, 1, 5, 1), Rating("b", 1, 1, 5, 2)]
        model = ContentTrainer(train, 4, config(weight_decay=.5), features(), metadata())
        before = model.parameter_hash()
        row = model.train_epoch()
        self.assertEqual(row["updates"], 0)
        self.assertEqual(row["skipped_batches"], 1)
        self.assertEqual(row["unmasked_negative_pairs"], 0)
        self.assertEqual(row["loss"], 0.)
        self.assertEqual(before, model.parameter_hash())

    def test_finite_parameter_and_gradient_guards_remain_active(self):
        bad = trainer()
        with torch.no_grad():
            bad.model["item"].projection[0].weight[0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            bad.train_epoch()
        healthy = trainer()
        handle = healthy.model["item"].projection[0].weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        try:
            with self.assertRaises(FloatingPointError):
                healthy.train_epoch()
        finally:
            handle.remove()

    def test_frozen_tensor_corruption_and_epoch_budget_are_rejected(self):
        for where in ("catalog", "train", "requires_grad"):
            model = trainer()
            if where == "catalog":
                model._feature_matrix[0, 0] = .5
            elif where == "train":
                model.model["item"].training_features[0, 0] = .5
            else:
                model.model["item"].training_features.requires_grad_(True)
            with self.subTest(where=where), self.assertRaises(ValueError):
                model.train_epoch()
        model = trainer(epochs=1)
        model.train_epoch()
        with self.assertRaises(RuntimeError):
            model.train_epoch()


class ContentInputTests(unittest.TestCase):
    def test_inputs_and_metadata_results_are_detached(self):
        feature, meta, train = features(), metadata(), events()
        originals = deepcopy((feature, meta, train))
        model = ContentTrainer(train, 4, config(), feature, meta)
        hashes_before = model.item_features_sha256, model.feature_metadata_sha256
        scores = model.score(1, [1, 90])
        feature[1][0] = -1.
        meta["encoder"]["dimension"] = 99
        train.reverse()
        self.assertEqual(model.score(1, [1, 90]), scores)
        self.assertEqual((model.item_features_sha256, model.feature_metadata_sha256), hashes_before)
        report = model.metadata()
        report["feature_metadata"]["encoder"]["dimension"] = 8
        self.assertEqual(model.metadata()["feature_metadata"], originals[1])
        model.train_epoch()

    def test_384_dimensional_vectors_work_without_importing_or_training_an_encoder(self):
        feature = {item: [1. if index == item - 1 else 0. for index in range(384)] for item in range(1, 5)}
        model = ContentTrainer(events(), 4, config(epochs=1), feature, {"source": "synthetic_384_basis"})
        self.assertEqual(model.feature_dimension, 384)
        self.assertEqual(model.model["item"].projection[0].in_features, model.config.dim + 384)
        self.assertFalse(model.metadata()["content_encoder_trained"])
        self.assertEqual(len(model.score(1, [1, 2])), 2)

    def test_invalid_features_reject_bool_nonfinite_wrong_norm_dimension_and_id(self):
        bads = [{}, {True: [1.]}, {0: [1.]}, {1: []}, {1: [True, 0.]},
                {1: [float("nan")]}, {1: [float("inf")]}, {1: [0., 0.]}, {1: [.5, .5]},
                {1: [1.], 2: [1., 0.]}, {1: (1.,)}, {1: [10**1000]},
                {1: [1.] + [0.] * 4096}]
        for bad in bads:
            with self.subTest(bad_type=type(bad)), self.assertRaises(ValueError):
                ContentTrainer(events(), 4, config(), bad, {})
        for value in (1.00005, .99995):
            tiny = {item: [value] for item in range(1, 5)}
            self.assertEqual(ContentTrainer(events(), 4, config(), tiny, {}).feature_dimension, 1)
        for value in (1.0002, .9998):
            with self.assertRaises(ValueError):
                ContentTrainer(events(), 4, config(), {item: [value] for item in range(1, 5)}, {})

    def test_invalid_metadata_missing_training_features_and_training_inputs_reject(self):
        for meta in ([], {1: "bad key"}, {"nan": float("nan")}, {"tuple": (1,)}, {"object": object()}):
            with self.subTest(meta_type=type(meta)), self.assertRaises(ValueError):
                ContentTrainer(events(), 4, config(), features(), meta)
        low_missing = events() + [Rating("missing_low", 1, 777, 1, 4)]
        with self.assertRaisesRegex(ValueError, "no content feature"):
            ContentTrainer(low_missing, 4, config(), features(), {})
        for train in ([], [events()[0], events()[0]], [Rating("low", 1, 1, 1, 1)], [{}]):
            with self.assertRaises(ValueError):
                ContentTrainer(train, 4, config(), features(), {})
        with self.assertRaises(ValueError):
            ContentTrainer(events(), True, config(), features(), {})
        with self.assertRaises(ValueError):
            ContentTrainer(events(), 4, {}, features(), {})

    def test_resource_bounds_fail_before_large_allocations(self):
        for name, limit in (("MAX_FEATURE_ENTRIES", 10), ("MAX_PARAMETERS", 10), ("MAX_METADATA_BYTES", 5)):
            with self.subTest(bound=name), patch.object(module, name, limit), self.assertRaises(ValueError):
                trainer()


class ContentCheckpointTests(unittest.TestCase):
    def test_checkpoint_hashes_must_bind_the_same_normalized_float_payload_after_load(self):
        def digest(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            trainer().save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["item_features"][0][1][0] = 1  # Integer JSON differs from the canonical saved float 1.0.
            payload["item_features_sha256"] = digest(payload["item_features"])
            payload["feature_binding_sha256"] = digest({"item_features_sha256": payload["item_features_sha256"],
                                                       "feature_metadata_sha256": payload["feature_metadata_sha256"]})
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load(path)

    def test_json_roundtrip_preserves_warm_cold_unknown_scores_and_inference_only(self):
        model = trainer(epochs=2)
        model.train_epoch()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            with patch.object(torch, "save", side_effect=AssertionError("pickle forbidden")), patch.object(torch, "load", side_effect=AssertionError("pickle forbidden")):
                model.save(path)
                restored = load(path)
            for user in (1, 3, 999):
                self.assertEqual(model.score(user, [90, 3, 2, 91]), restored.score(user, [90, 3, 2, 91]))
            self.assertEqual(model.parameter_hash(), restored.parameter_hash())
            self.assertEqual(model.item_features_sha256, restored.item_features_sha256)
            self.assertEqual(model.feature_binding_sha256, restored.feature_binding_sha256)
            self.assertEqual(restored.metadata()["feature_metadata"], metadata())
            self.assertIsNone(restored._optimizer)
            with self.assertRaises(RuntimeError):
                restored.train_epoch()
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                model.save(path)
            self.assertEqual(path.read_bytes(), original)

    def test_checkpoint_rejects_hash_shape_feature_metadata_vocab_and_count_tampering(self):
        model = trainer()
        with tempfile.TemporaryDirectory() as temporary:
            source, bad = Path(temporary) / "source.json", Path(temporary) / "bad.json"
            model.save(source)
            original = json.loads(source.read_text(encoding="utf-8"))
            name = next(iter(original["state_dict"]))
            mutations = {
                "shape": lambda c: c["state_dict"][name].__setitem__("shape", [999]),
                "shape_bool": lambda c: c["state_dict"][name]["shape"].__setitem__(0, True),
                "tensor_nan": lambda c: c["state_dict"][name]["values"].__setitem__(0, float("nan")),
                "tensor_bool": lambda c: c["state_dict"][name]["values"].__setitem__(0, True),
                "parameter_hash": lambda c: c.__setitem__("parameter_hash", "0" * 64),
                "unit_feature_changed": lambda c: c["item_features"][0].__setitem__(1, [0., 1., 0., 0.]),
                "feature_bool": lambda c: c["item_features"][0][1].__setitem__(0, True),
                "feature_id_bool": lambda c: c["item_features"][0].__setitem__(0, True),
                "duplicate_feature": lambda c: c["item_features"].append(c["item_features"][0]),
                "feature_order": lambda c: c["item_features"].reverse(),
                "feature_dimension": lambda c: c.__setitem__("feature_dimension", 5),
                "feature_dimension_bool": lambda c: c.__setitem__("feature_dimension", True),
                "metadata": lambda c: c["feature_metadata"].__setitem__("source", "changed"),
                "binding_hash": lambda c: c.__setitem__("feature_binding_sha256", "0" * 64),
                "item_ids": lambda c: c["item_ids"].__setitem__(0, 777),
                "user_ids": lambda c: c["user_ids"].__setitem__(0, True),
                "counts": lambda c: c["positive_counts"].__setitem__(0, 99),
                "missing_config": lambda c: c["config"].pop("lr"),
                "extra_key": lambda c: c.__setitem__("pickle", "rejected"),
                "extra_tensor": lambda c: c["state_dict"].__setitem__("item.features", {}),
            }
            for label, mutate in mutations.items():
                value = deepcopy(original)
                mutate(value)
                bad.write_text(json.dumps(value), encoding="utf-8")
                with self.subTest(mutation=label), self.assertRaises(ValueError):
                    load(bad)
            bad.write_text(source.read_text(encoding="utf-8").replace('"schema_version":1', '"schema_version":1,"schema_version":1'), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(bad)

    def test_nonfinite_parameters_corrupted_frozen_features_and_size_bounds_reject_save(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            model = trainer()
            with patch.object(module, "MAX_CHECKPOINT_BYTES", 10), self.assertRaises(ValueError):
                model.save(path)
            self.assertFalse(path.exists())
            model.model["item"].training_features[0, 0] = .4
            with self.assertRaises(ValueError):
                model.save(path)
            model = trainer()
            with torch.no_grad():
                model.model["item"].projection[0].weight[0, 0] = float("inf")
            with self.assertRaises(FloatingPointError):
                model.save(path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
