"""CPU ID/content two-tower with immutable, externally encoded item features.

Only train interactions enter optimization. Static catalog features may include
held-out items, whose ID input is a fixed zero vector, never an untrained random
embedding. The upstream encoder and feature provenance are not learned here.
Real-data checkpoints contain IDs/features and must remain in ignored storage.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import Rating, integer
from .two_tower import (
    TrainConfig, Trainer, MAX_EVENTS, MAX_VOCAB, MAX_MASK_ENTRIES,
    MAX_PARAMETERS, MAX_CHECKPOINT_BYTES, _config, _cpu_deterministic,
    _finite, _read_json, _require_finite, _model,
)

MAX_FEATURE_DIM = 4096
MAX_FEATURE_ENTRIES = 4_000_000
MAX_METADATA_BYTES = 1024 * 1024
NORM_TOLERANCE = 1e-4


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _json_value(value, depth=0):
    if depth > 32:
        return False
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is dict:
        return all(type(k) is str and _json_value(v, depth + 1) for k, v in value.items())
    return type(value) is list and all(_json_value(v, depth + 1) for v in value)


def _features(item_features, feature_metadata):
    if type(item_features) is not dict or not 1 <= len(item_features) <= MAX_VOCAB:
        raise ValueError("item_features must be a nonempty bounded dict")
    for item in item_features:
        integer(item, "feature item_id", 1)
    if type(feature_metadata) is not dict or not _json_value(feature_metadata):
        raise ValueError("feature_metadata must be a finite JSON object with string keys")
    try:
        metadata_text = _canonical(feature_metadata)
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise ValueError("invalid feature metadata") from None
    if len(metadata_text.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("feature metadata exceeds bound")
    result, dimension = {}, None
    for item in sorted(item_features):
        values = item_features[item]
        if type(values) is not list or not 1 <= len(values) <= MAX_FEATURE_DIM:
            raise ValueError("feature vectors must be nonempty bounded lists")
        if dimension is None:
            dimension = len(values)
            if len(item_features) * dimension > MAX_FEATURE_ENTRIES:
                raise ValueError("catalog feature matrix exceeds bound")
        if len(values) != dimension:
            raise ValueError("feature dimensions differ")
        converted = []
        for value in values:
            _finite(value, "feature value", -1.0001, 1.0001)
            converted.append(float(value))
        norm = math.sqrt(math.fsum(value * value for value in converted))
        if abs(norm - 1.0) > NORM_TOLERANCE:
            raise ValueError("feature vectors must have unit L2 norm within 1e-4")
        result[item] = tuple(converted)
    return result, json.loads(metadata_text), dimension


class _ContentItemTower(nn.Module):
    def __init__(self, embedding, training_features, config):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding.detach().clone(), freeze=False)
        self.projection = nn.Sequential(
            nn.Linear(config.dim + training_features.shape[1], config.hidden_dim, dtype=torch.float32),
            nn.ReLU(), nn.Linear(config.hidden_dim, config.dim, dtype=torch.float32))
        # Not a parameter and not duplicated in state_dict/checkpoint. The
        # separately hashed frozen feature payload reconstructs this buffer.
        self.register_buffer("training_features", training_features.detach().clone(), persistent=False)

    def forward(self, indices):
        return self.project(self.embedding(indices), self.training_features[indices])

    def project(self, id_vectors, content_vectors):
        return F.normalize(self.projection(torch.cat((id_vectors, content_vectors), dim=-1)), p=2, dim=-1, eps=1e-12)

    def catalog_vectors(self, id_indices, content_vectors):
        id_vectors = torch.zeros((len(id_indices), self.embedding.embedding_dim), dtype=torch.float32, device="cpu")
        known = id_indices >= 0
        id_vectors[known] = self.embedding(id_indices[known])
        return self.project(id_vectors, content_vectors)


class ContentTrainer(Trainer):
    model_name = "frozen_content_and_train_id_two_tower"

    def __init__(self, train_events, positive_threshold, config: TrainConfig,
                 item_features: dict[int, list[float]], feature_metadata: dict):
        if type(config) is not TrainConfig:
            raise ValueError("config must be TrainConfig")
        integer(positive_threshold, "positive_threshold", 1, 5)
        frozen, metadata, dimension = _features(item_features, feature_metadata)
        events = []
        for event in train_events:
            if not isinstance(event, Rating):
                raise ValueError("train_events must contain Rating objects")
            if event.item_id not in frozen:
                raise ValueError("training item has no content feature")
            events.append(event)
            if len(events) > MAX_EVENTS:
                raise ValueError("training event count exceeds bound")
        super().__init__(events, positive_threshold, config)
        parameter_count = sum(p.numel() for p in self.model.parameters()) + dimension * config.hidden_dim
        if parameter_count > MAX_PARAMETERS:
            raise ValueError("content model parameter count exceeds bound")
        self._initialize_content(frozen, metadata, dimension)
        self._optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr,
                                            weight_decay=config.weight_decay, foreach=False)

    def _initialize_content(self, frozen, metadata, dimension):
        self._features, self._feature_metadata, self.feature_dimension = frozen, metadata, dimension
        self.catalog_item_ids = sorted(frozen)
        self._catalog_index = {item: index for index, item in enumerate(self.catalog_item_ids)}
        self.item_features_sha256 = _digest([[item, list(frozen[item])] for item in self.catalog_item_ids])
        self.feature_metadata_sha256 = _digest(metadata)
        self.feature_binding_sha256 = _digest({"item_features_sha256": self.item_features_sha256,
                                               "feature_metadata_sha256": self.feature_metadata_sha256})
        self._feature_matrix = torch.tensor([frozen[item] for item in self.catalog_item_ids], dtype=torch.float32)
        self._catalog_id_indices = torch.tensor([self.item_to_index.get(item, -1) for item in self.catalog_item_ids], dtype=torch.long)
        train_features = torch.tensor([frozen[item] for item in self.item_ids], dtype=torch.float32)
        embedding = self.model["item"].embedding.weight
        # Keep the original user tower and train-ID embedding initialization.
        # The larger item projection has its own fixed stream, independent of
        # catalog size, metadata contents and another experiment's global RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed + 1)
            self.model["item"] = _ContentItemTower(embedding, train_features, self.config)
        self._clear_cache()

    def _verify_frozen_features(self):
        if (_digest([[item, list(self._features[item])] for item in self.catalog_item_ids]) != self.item_features_sha256
                or _digest(self._feature_metadata) != self.feature_metadata_sha256):
            raise ValueError("frozen feature payload or metadata changed")
        expected = torch.tensor([self._features[item] for item in self.catalog_item_ids], dtype=torch.float32)
        train_expected = torch.tensor([self._features[item] for item in self.item_ids], dtype=torch.float32)
        if (self._feature_matrix.requires_grad or self.model["item"].training_features.requires_grad
                or not torch.equal(expected, self._feature_matrix)
                or not torch.equal(train_expected, self.model["item"].training_features)):
            raise ValueError("frozen feature tensor changed or became trainable")

    def train_epoch(self):
        self._verify_frozen_features()
        result = super().train_epoch()
        self._verify_frozen_features()
        return result

    def score(self, user_id, candidate_ids) -> list[float]:
        integer(user_id, "user_id", 1)
        if not isinstance(candidate_ids, (list, tuple)) or len(candidate_ids) > MAX_VOCAB:
            raise ValueError("candidate_ids must be a bounded list/tuple")
        for item in candidate_ids:
            integer(item, "candidate item_id", 1)
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("duplicate candidate item_id")
        if any(item not in self._catalog_index for item in candidate_ids):
            raise ValueError("candidate has no content feature")
        if user_id not in self.user_to_index:
            return [float(self.positive_counts.get(item, 0)) for item in candidate_ids]
        if not candidate_ids:
            return []
        self.model.eval()
        with torch.inference_mode():
            if self._item_vectors is None:
                self._item_vectors = self.model["item"].catalog_vectors(self._catalog_id_indices, self._feature_matrix)
                _require_finite(self._item_vectors, "content item vectors")
            if self._last_user != user_id:
                user = self.model["user"](torch.tensor([self.user_to_index[user_id]], dtype=torch.long))[0]
                scores = self._item_vectors @ user
                _require_finite(scores, "content score")
                self._last_user_scores = scores.clamp(-1, 1).tolist()
                self._last_user = user_id
            return [self._last_user_scores[self._catalog_index[item]] for item in candidate_ids]

    def metadata(self):
        report = super().metadata()
        report.pop("unknown_item_known_user_score")
        report.update(architecture="user_id_tower_and_concat_train_id_frozen_content_item_tower",
                      feature_dimension=self.feature_dimension, catalog_items_with_features=len(self.catalog_item_ids),
                      feature_metadata=deepcopy(self._feature_metadata), item_features_sha256=self.item_features_sha256,
                      feature_metadata_sha256=self.feature_metadata_sha256, feature_binding_sha256=self.feature_binding_sha256,
                      item_features_hash_definition="canonical_json(sorted [[integer_item_id, float_vector]], UTF8, compact, sorted object keys)",
                      content_encoder_trained=False, content_features_trainable=False,
                      unknown_item_id_policy="fixed_zero_id_vector_plus_available_frozen_content",
                      missing_candidate_feature_policy="reject", parameter_count=sum(p.numel() for p in self.model.parameters()))
        return report

    def save(self, path):
        self._verify_frozen_features()
        parameter_hash = self.parameter_hash()
        state = {name: {"shape": list(tensor.shape), "dtype": "float32", "values": tensor.detach().cpu().reshape(-1).tolist()}
                 for name, tensor in self.model.state_dict().items()}
        checkpoint = {"format": "rolerec_content_two_tower_json", "schema_version": 1,
            "config": asdict(self.config), "positive_threshold": self.positive_threshold,
            "user_ids": self.user_ids, "item_ids": self.item_ids,
            "positive_counts": [self.positive_counts[item] for item in self.item_ids],
            "training_counts": self.training_counts, "completed_epochs": self.completed_epochs,
            "feature_dimension": self.feature_dimension,
            "item_features": [[item, list(self._features[item])] for item in self.catalog_item_ids],
            "feature_metadata": self._feature_metadata, "item_features_sha256": self.item_features_sha256,
            "feature_metadata_sha256": self.feature_metadata_sha256, "feature_binding_sha256": self.feature_binding_sha256,
            "state_dict": state, "parameter_hash": parameter_hash}
        encoded = _canonical(checkpoint) + "\n"
        if len(encoded.encode("utf-8")) > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint exceeds size bound")
        with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)


def load(path) -> ContentTrainer:
    """Restore an inference-only finite JSON checkpoint, including frozen features."""
    value = _read_json(path, MAX_CHECKPOINT_BYTES)
    keys = {"format", "schema_version", "config", "positive_threshold", "user_ids", "item_ids",
            "positive_counts", "training_counts", "completed_epochs", "feature_dimension", "item_features",
            "feature_metadata", "item_features_sha256", "feature_metadata_sha256", "feature_binding_sha256",
            "state_dict", "parameter_hash"}
    if (type(value) is not dict or set(value) != keys or value["format"] != "rolerec_content_two_tower_json"
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise ValueError("unsupported content checkpoint format")
    config = _config(value["config"])
    if set(value["config"]) != {field.name for field in fields(TrainConfig)}:
        raise ValueError("checkpoint config must be complete")
    integer(value["positive_threshold"], "positive_threshold", 1, 5)
    integer(value["completed_epochs"], "completed_epochs", 0, config.epochs)
    integer(value["feature_dimension"], "feature_dimension", 1, MAX_FEATURE_DIM)
    for key in ("user_ids", "item_ids"):
        ids = value[key]
        if type(ids) is not list or not 1 <= len(ids) <= MAX_VOCAB:
            raise ValueError("invalid checkpoint vocabulary")
        for identity in ids:
            integer(identity, "vocabulary ID", 1)
        if ids != sorted(set(ids)):
            raise ValueError("checkpoint vocabulary must be sorted and unique")
    if len(value["user_ids"]) * len(value["item_ids"]) > MAX_MASK_ENTRIES:
        raise ValueError("checkpoint positive matrix exceeds bound")
    feature_rows = value["item_features"]
    if type(feature_rows) is not list or not 1 <= len(feature_rows) <= MAX_VOCAB:
        raise ValueError("invalid checkpoint feature rows")
    feature_map = {}
    for row in feature_rows:
        if type(row) is not list or len(row) != 2:
            raise ValueError("invalid checkpoint feature row")
        item = integer(row[0], "feature item_id", 1)
        if item in feature_map:
            raise ValueError("duplicate checkpoint feature ID")
        feature_map[item] = row[1]
    if list(feature_map) != sorted(feature_map):
        raise ValueError("checkpoint feature IDs must be sorted")
    frozen, metadata, dimension = _features(feature_map, value["feature_metadata"])
    if dimension != value["feature_dimension"] or not set(value["item_ids"]) <= set(frozen):
        raise ValueError("checkpoint train IDs or feature dimension disagree")
    normalized_rows = [[item, list(frozen[item])] for item in sorted(frozen)]
    if (_digest(feature_rows) != value["item_features_sha256"]
            or _digest(normalized_rows) != value["item_features_sha256"]
            or _digest(metadata) != value["feature_metadata_sha256"]
            or _digest({"item_features_sha256": value["item_features_sha256"], "feature_metadata_sha256": value["feature_metadata_sha256"]}) != value["feature_binding_sha256"]):
        raise ValueError("checkpoint feature payload/metadata hash mismatch")
    counts = value["training_counts"]
    if type(counts) is not dict or set(counts) != {"train_events", "positive_events", "positive_pairs", "users_with_any_train_event"}:
        raise ValueError("invalid checkpoint training counts")
    for name, count in counts.items():
        integer(count, name, 1, MAX_EVENTS)
    frequencies = value["positive_counts"]
    if type(frequencies) is not list or len(frequencies) != len(value["item_ids"]):
        raise ValueError("invalid checkpoint positive frequencies")
    for frequency in frequencies:
        integer(frequency, "positive frequency", 1, MAX_EVENTS)
    if (sum(frequencies) != counts["positive_events"]
            or not max(len(value["user_ids"]), len(value["item_ids"])) <= counts["positive_pairs"] <= counts["positive_events"] <= counts["train_events"]
            or not len(value["user_ids"]) <= counts["users_with_any_train_event"] <= counts["train_events"]):
        raise ValueError("inconsistent checkpoint training counts")
    _cpu_deterministic()
    trainer = ContentTrainer.__new__(ContentTrainer)
    trainer.config, trainer.positive_threshold = config, value["positive_threshold"]
    trainer.user_ids, trainer.item_ids = value["user_ids"], value["item_ids"]
    trainer.user_to_index = {item: i for i, item in enumerate(trainer.user_ids)}
    trainer.item_to_index = {item: i for i, item in enumerate(trainer.item_ids)}
    trainer.positive_counts = dict(zip(trainer.item_ids, frequencies))
    trainer.training_counts, trainer.completed_epochs = counts, value["completed_epochs"]
    trainer.model = _model(len(trainer.user_ids), len(trainer.item_ids), config)
    if sum(p.numel() for p in trainer.model.parameters()) + dimension * config.hidden_dim > MAX_PARAMETERS:
        raise ValueError("checkpoint content model parameter count exceeds bound")
    trainer._initialize_content(frozen, metadata, dimension)
    state, template = value["state_dict"], trainer.model.state_dict()
    if type(state) is not dict or set(state) != set(template):
        raise ValueError("checkpoint state_dict keys disagree")
    restored = {}
    for name, original in template.items():
        entry = state[name]
        if (type(entry) is not dict or set(entry) != {"shape", "dtype", "values"}
                or type(entry["shape"]) is not list or any(type(n) is not int for n in entry["shape"])
                or entry["shape"] != list(original.shape) or entry["dtype"] != "float32"
                or type(entry["values"]) is not list or len(entry["values"]) != original.numel()):
            raise ValueError("invalid checkpoint tensor shape/type")
        for number in entry["values"]:
            _finite(number, "checkpoint tensor value", -3.4028234663852886e38, 3.4028234663852886e38)
        tensor = torch.tensor(entry["values"], dtype=torch.float32).reshape(original.shape)
        _require_finite(tensor, "loaded content parameter")
        restored[name] = tensor
    trainer.model.load_state_dict(restored, strict=True)
    if type(value["parameter_hash"]) is not str or trainer.parameter_hash() != value["parameter_hash"]:
        raise ValueError("checkpoint parameter hash mismatch")
    trainer._inference_only = True
    trainer._optimizer = trainer._train_pairs = trainer._positive_matrix = None
    trainer._clear_cache()
    trainer._verify_frozen_features()
    return trainer
