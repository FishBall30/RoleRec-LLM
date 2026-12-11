"""CPU ranking on observed ratings: mean pooling versus simplified DIN.

No unobserved negatives, validation events, or test labels enter this module.
The JSON checkpoint is inference-only and requires the original train/features
inputs. For MovieLens it contains private IDs and belongs in ignored storage.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import struct

import torch
from torch import nn
from torch.nn import functional as F

from .data import integer
from .ranking_data import PositiveHistoryIndex, validated_event
from .two_tower import _cpu_deterministic, _finite, _read_json, _require_finite

FEATURE_DIM = 384
MAX_EVENTS = 2_000_000
MAX_VOCAB = 100_000
MAX_FEATURE_VALUES = 40_000_000
MAX_PARAMETERS = 4_000_000
MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024
MAX_BATCH_ELEMENTS = 32_000_000


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True, slots=True)
class RankerConfig:
    embedding_dim: int = 32
    hidden_dim: int = 64
    attention_hidden: int = 32
    max_history: int = 20
    batch_size: int = 512
    epochs: int = 5
    lr: float = .001
    weight_decay: float = .0001
    seed: int = 20261211
    score_batch_size: int = 512

    def __post_init__(self):
        for name, upper in (("embedding_dim", 128), ("hidden_dim", 512),
                            ("attention_hidden", 512), ("max_history", 256),
                            ("batch_size", 4096), ("epochs", 100),
                            ("score_batch_size", 4096)):
            integer(getattr(self, name), name, 1, upper)
        integer(self.seed, "seed", 0, 2**32 - 1)
        _finite(self.lr, "lr", 0, 1, open_min=True)
        _finite(self.weight_decay, "weight_decay", 0, 1)
        # Bound dense history feature/activation intermediates before allocation.
        width = max(FEATURE_DIM + self.embedding_dim, 4 * self.embedding_dim,
                    self.attention_hidden)
        if max(self.batch_size, self.score_batch_size) * self.max_history * width > MAX_BATCH_ELEMENTS:
            raise ValueError("batch/history activation bound exceeded")


def _config(value):
    if type(value) is not dict or not set(value).issubset({f.name for f in fields(RankerConfig)}):
        raise ValueError("unsupported ranking config fields")
    return RankerConfig(**value)


def load_config(path) -> RankerConfig:
    return _config(_read_json(path, 64 * 1024))


def _feature_rows(features):
    if (type(features) is not dict or not features or len(features) > MAX_VOCAB
            or len(features) * FEATURE_DIM > MAX_FEATURE_VALUES):
        raise ValueError("features must be a nonempty bounded ID to vector dict")
    for item in features:
        integer(item, "feature item_id", 1)
    rows = []
    for item in sorted(features):
        row = features[item]
        if type(row) not in (list, tuple) or len(row) != FEATURE_DIM:
            raise ValueError("features must have exactly 384 dimensions")
        values = []
        for value in row:
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and abs(value) <= 1.0001
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("feature must be finite, numeric, non-bool and normalized")
            values.append(float(value))
        if abs(math.sqrt(math.fsum(v * v for v in values)) - 1.0) > 1e-4:
            raise ValueError("feature L2 norm must be within 1e-4 of one")
        rows.append([item, values])
    return rows


class _Ranker(nn.Module):
    def __init__(self, user_count, item_count, config, model_kind):
        super().__init__()
        d = config.embedding_dim
        # Initialize common components in the same order for the two arms.
        self.user_embedding = nn.Embedding(user_count + 1, d, padding_idx=0, dtype=torch.float32)
        self.item_embedding = nn.Embedding(item_count + 1, d, padding_idx=0, dtype=torch.float32)
        self.item_projection = nn.Linear(d + FEATURE_DIM, d, dtype=torch.float32)
        self.head = nn.Sequential(nn.Linear(3 * d, config.hidden_dim, dtype=torch.float32),
                                  nn.ReLU(), nn.Linear(config.hidden_dim, 1, dtype=torch.float32))
        self.model_kind = model_kind
        self.attention = (nn.Sequential(nn.Linear(4 * d, config.attention_hidden, dtype=torch.float32),
                                       nn.ReLU(), nn.Linear(config.attention_hidden, 1, dtype=torch.float32))
                          if model_kind == "din" else None)

    def item_vectors(self, indices, features):
        return F.relu(self.item_projection(torch.cat((self.item_embedding(indices), features), dim=-1)))

    def interest(self, target, history, mask):
        if self.attention is None:
            return (history * mask.unsqueeze(-1)).sum(1) / mask.sum(1).clamp_min(1).unsqueeze(-1)
        target = target.unsqueeze(1).expand_as(history)
        activation = torch.cat((history, target, history - target, history * target), dim=-1)
        # Original local activation idea, not softmax attention. Weights may be
        # signed and do not sum to one. No Dice/minibatch-aware regularization.
        weights = self.attention(activation).squeeze(-1) * mask
        return (history * weights.unsqueeze(-1)).sum(1)

    def logits(self, users, target, history, mask):
        interest = self.interest(target, history, mask)
        return self.head(torch.cat((self.user_embedding(users), target, interest), dim=-1)).squeeze(-1)


class RankerTrainer:
    def __init__(self, train_events, features, config: RankerConfig, *, model_kind="mlp", positive_threshold=4):
        if type(config) is not RankerConfig or type(model_kind) is not str or model_kind not in ("mlp", "din"):
            raise ValueError("expected RankerConfig and model_kind mlp/din")
        integer(positive_threshold, "positive_threshold", 1, 5)
        events = []
        try:
            source = iter(train_events)
        except TypeError as exc:
            raise ValueError("train_events must be iterable") from exc
        for event in source:
            events.append(validated_event(event))
            if len(events) > MAX_EVENTS:
                raise ValueError("too many train events")
        if not events:
            raise ValueError("ranking requires observed train events")
        self.history = PositiveHistoryIndex(events, positive_threshold, config.max_history)
        self._events = tuple(sorted(events, key=lambda e: (e.timestamp, e.user_id, e.item_id, e.event_id)))
        rows = _feature_rows(features)
        self.catalog_ids = tuple(row[0] for row in rows)
        self._feature_indices = {item: i + 1 for i, item in enumerate(self.catalog_ids)}
        self.user_ids = tuple(sorted({e.user_id for e in self._events}))
        self.item_ids = tuple(sorted({e.item_id for e in self._events}))
        if max(len(self.user_ids), len(self.item_ids)) > MAX_VOCAB:
            raise ValueError("train ID vocabulary exceeds bound")
        if not set(self.item_ids).issubset(self._feature_indices):
            raise ValueError("missing feature for a training item")
        self.user_to_index = {u: i + 1 for i, u in enumerate(self.user_ids)}
        self.item_to_index = {item: i + 1 for i, item in enumerate(self.item_ids)}
        self.config, self.model_kind, self.positive_threshold = config, model_kind, positive_threshold
        self.train_events_sha256 = self.history.train_events_sha256
        self.item_features_sha256 = hashlib.sha256(_canonical(rows)).hexdigest()
        self.completed_epochs = 0
        self._inference_only = False
        d, h, a = config.embedding_dim, config.hidden_dim, config.attention_hidden
        count = ((len(self.user_ids) + len(self.item_ids) + 2) * d + (d + FEATURE_DIM + 1) * d
                 + (3 * d + 1) * h + h + 1 + ((4 * d + 1) * a + a + 1 if model_kind == "din" else 0))
        if count > MAX_PARAMETERS:
            raise ValueError("model parameter count exceeds bound")
        _cpu_deterministic()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.model = _Ranker(len(self.user_ids), len(self.item_ids), config, model_kind).cpu()
        # Frozen content is separate from trainable state and optimizer. Row 0
        # is padding only; a cold item still has its real content feature row.
        self._features = torch.tensor([[0.0] * FEATURE_DIM] + [row[1] for row in rows], dtype=torch.float32)
        self._catalog_train_indices = torch.tensor([0] + [self.item_to_index.get(i, 0) for i in self.catalog_ids])
        self._optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr,
                                            weight_decay=config.weight_decay, foreach=False)
        self._clear_cache()

    def _clear_cache(self):
        self._item_vectors = None

    def _history_tensors(self, histories):
        length = max(1, max((len(history) for history in histories), default=0))
        indices = torch.zeros((len(histories), length), dtype=torch.long)
        for row, history in enumerate(histories):
            if history:
                indices[row, :len(history)] = torch.tensor([self._feature_indices[item] for item in history])
        return indices, indices != 0

    def parameter_hash(self):
        digest = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            _require_finite(tensor, "parameter")
            digest.update(_canonical([name, list(tensor.shape), "float32"]))
            values = tensor.detach().reshape(-1).tolist()
            digest.update(struct.pack(f"<{len(values)}f", *values))
        return digest.hexdigest()

    def train_epoch(self):
        if self._inference_only:
            raise RuntimeError("checkpoint supports inference, not optimizer resumption")
        if self.completed_epochs >= self.config.epochs:
            raise RuntimeError("configured epoch budget exhausted")
        _cpu_deterministic()
        self._clear_cache()
        self.model.train()
        before = self.parameter_hash()
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed + self.completed_epochs)
        order = torch.randperm(len(self._events), generator=generator).tolist()
        total_loss = 0.0
        batches = empty_histories = history_events = positives = 0
        max_gradient = 0.0
        for offset in range(0, len(order), self.config.batch_size):
            events = [self._events[i] for i in order[offset:offset + self.config.batch_size]]
            histories = [self.history.prefix(e.user_id, e.timestamp) for e in events]
            empty_histories += sum(not h for h in histories)
            history_events += sum(map(len, histories))
            users = torch.tensor([self.user_to_index[e.user_id] for e in events])
            targets = torch.tensor([self._feature_indices[e.item_id] for e in events])
            hist_indices, mask = self._history_tensors(histories)
            labels = torch.tensor([float(e.rating >= self.positive_threshold) for e in events])
            positives += int(labels.sum())
            self._optimizer.zero_grad(set_to_none=True)
            target = self.model.item_vectors(self._catalog_train_indices[targets], self._features[targets])
            hist = self.model.item_vectors(self._catalog_train_indices[hist_indices], self._features[hist_indices])
            logits = self.model.logits(users, target, hist, mask)
            _require_finite(logits, "train logits")
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            _require_finite(loss, "BCE loss")
            loss.backward()
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    _require_finite(parameter.grad, "gradient")
                    max_gradient = max(max_gradient, float(parameter.grad.abs().max()))
            self._optimizer.step()
            for parameter in self.model.parameters():
                _require_finite(parameter, "parameter after update")
            total_loss += float(loss.detach()) * len(events)
            batches += 1
        self.completed_epochs += 1
        self._clear_cache()
        return {"epoch": self.completed_epochs, "loss": total_loss / len(order),
                "loss_definition": "mean_observed_event_BCEWithLogits",
                "observed_events": len(order), "positive_events": positives,
                "negative_events": len(order) - positives, "updates": batches, "batches": batches,
                "empty_prefix_histories": empty_histories, "positive_history_events_used": history_events,
                "max_abs_gradient": max_gradient, "parameter_hash_before": before,
                "parameter_hash": self.parameter_hash()}

    def _vectors(self):
        if self._item_vectors is None:
            chunks = []
            for offset in range(0, len(self._features), self.config.score_batch_size):
                ids = self._catalog_train_indices[offset:offset + self.config.score_batch_size]
                features = self._features[offset:offset + self.config.score_batch_size]
                chunks.append(self.model.item_vectors(ids, features))
            self._item_vectors = torch.cat(chunks)
            # Projection bias can be nonzero; padded history is explicitly zero.
            self._item_vectors[0].zero_()
            _require_finite(self._item_vectors, "cached item vectors")
        return self._item_vectors

    def score(self, user_id, candidate_ids):
        integer(user_id, "user_id", 1)
        if type(candidate_ids) not in (list, tuple) or len(candidate_ids) > MAX_VOCAB:
            raise ValueError("candidates must be a bounded list/tuple")
        for item in candidate_ids:
            integer(item, "candidate item_id", 1)
            if item not in self._feature_indices:
                raise ValueError("candidate is missing content features")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("duplicate candidate ID")
        if not candidate_ids:
            return []
        self.model.eval()
        result = []
        with torch.inference_mode():
            vectors = self._vectors()
            indices, mask = self._history_tensors([self.history.frozen(user_id)])
            history = vectors[indices]
            for offset in range(0, len(candidate_ids), self.config.score_batch_size):
                items = candidate_ids[offset:offset + self.config.score_batch_size]
                target = vectors[torch.tensor([self._feature_indices[item] for item in items])]
                users = torch.full((len(items),), self.user_to_index.get(user_id, 0), dtype=torch.long)
                scores = self.model.logits(users, target, history.expand(len(items), -1, -1), mask.expand(len(items), -1))
                _require_finite(scores, "score logits")
                result.extend(scores.tolist())
        return result

    def score_pairs(self, user_ids, item_ids):
        if (type(user_ids) not in (list, tuple) or type(item_ids) not in (list, tuple)
                or len(user_ids) != len(item_ids) or len(user_ids) > MAX_EVENTS):
            raise ValueError("score pairs must be equally sized bounded sequences")
        grouped = {}
        for user, item in zip(user_ids, item_ids):
            integer(user, "user_id", 1)
            integer(item, "item_id", 1)
            grouped.setdefault(user, {})[item] = None
        for user, values in grouped.items():
            values.update(zip(values, self.score(user, list(values))))
        return [grouped[user][item] for user, item in zip(user_ids, item_ids)]

    def metadata(self):
        return {"model_kind": self.model_kind, "config": asdict(self.config),
                "positive_threshold": self.positive_threshold, "observed_train_events": len(self._events),
                "positive_train_events": sum(e.rating >= self.positive_threshold for e in self._events),
                "negative_train_events": sum(e.rating < self.positive_threshold for e in self._events),
                "train_users": len(self.user_ids), "train_items": len(self.item_ids),
                "catalog_items": len(self.catalog_ids), "feature_dimension": FEATURE_DIM,
                "train_id_vocabulary": "all_observed_train_events_including_low_ratings",
                "train_events_sha256": self.train_events_sha256, "item_features_sha256": self.item_features_sha256,
                "parameter_hash": self.parameter_hash(), "parameter_count": sum(p.numel() for p in self.model.parameters()),
                "completed_epochs": self.completed_epochs, "inference_only": self._inference_only,
                "device": "cpu", "dtype": "float32", "torch_threads": torch.get_num_threads(),
                "torch_version": torch.__version__, "content_frozen": True,
                "unknown_and_padding_id": "fixed_zero_embedding", "unknown_user_policy": "zero_id_empty_history",
                "training_history": "positive_train_events_strict_timestamp_before_current_event_last_L",
                "evaluation_history": "frozen_positive_train_events_last_L",
                "training_labels": "observed_rating_ge_threshold; all_lower_observed_ratings_negative",
                "unobserved_negative_sampling": False, "output": "raw_logit",
                "interest": ("masked_mean" if self.model_kind == "mlp" else
                             "signed_unnormalized_local_activation_weighted_sum_[h,t,h-t,h*t]"),
                "dice": False, "minibatch_aware_regularization": False}

    def save(self, path):
        checkpoint = {"format": "rolerec_ranker_json", "schema_version": 1,
                      "config": asdict(self.config), "model_kind": self.model_kind,
                      "positive_threshold": self.positive_threshold,
                      "train_events_sha256": self.train_events_sha256,
                      "item_features_sha256": self.item_features_sha256,
                      "user_ids": list(self.user_ids), "item_ids": list(self.item_ids),
                      "completed_epochs": self.completed_epochs, "parameter_hash": self.parameter_hash(),
                      "state_dict": {name: {"shape": list(tensor.shape), "dtype": "float32",
                                            "values": tensor.detach().reshape(-1).tolist()}
                                     for name, tensor in self.model.state_dict().items()}}
        checkpoint["checkpoint_sha256"] = hashlib.sha256(_canonical(checkpoint)).hexdigest()
        encoded = _canonical(checkpoint) + b"\n"
        if len(encoded) > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint exceeds size bound")
        with Path(path).open("xb") as stream:
            stream.write(encoded)


def load_ranker(path, train_events, features):
    value = _read_json(path, MAX_CHECKPOINT_BYTES)
    keys = {"format", "schema_version", "config", "model_kind", "positive_threshold",
            "train_events_sha256", "item_features_sha256", "user_ids", "item_ids",
            "completed_epochs", "parameter_hash", "state_dict", "checkpoint_sha256"}
    if (type(value) is not dict or set(value) != keys or value["format"] != "rolerec_ranker_json"
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise ValueError("invalid ranker checkpoint schema")
    payload = {key: item for key, item in value.items() if key != "checkpoint_sha256"}
    if hashlib.sha256(_canonical(payload)).hexdigest() != value["checkpoint_sha256"]:
        raise ValueError("checkpoint content/config hash mismatch")
    config = _config(value["config"])
    if set(value["config"]) != {f.name for f in fields(RankerConfig)}:
        raise ValueError("checkpoint must specify the complete config")
    integer(value["completed_epochs"], "completed_epochs", 0, config.epochs)
    trainer = RankerTrainer(train_events, features, config, model_kind=value["model_kind"],
                            positive_threshold=value["positive_threshold"])
    for key in ("train_events_sha256", "item_features_sha256"):
        if value[key] != getattr(trainer, key):
            raise ValueError("checkpoint input identity mismatch: " + key)
    if (_canonical(value["user_ids"]) != _canonical(list(trainer.user_ids))
            or _canonical(value["item_ids"]) != _canonical(list(trainer.item_ids))):
        raise ValueError("checkpoint ID vocabulary mismatch")
    expected = trainer.model.state_dict()
    if type(value["state_dict"]) is not dict or set(value["state_dict"]) != set(expected):
        raise ValueError("checkpoint parameter names mismatch")
    restored = {}
    for name, target in expected.items():
        entry = value["state_dict"][name]
        if (type(entry) is not dict or set(entry) != {"shape", "dtype", "values"}
                or _canonical(entry["shape"]) != _canonical(list(target.shape))
                or entry["dtype"] != "float32" or type(entry["values"]) is not list
                or len(entry["values"]) != target.numel()):
            raise ValueError("checkpoint parameter shape/dtype mismatch")
        for scalar in entry["values"]:
            _finite(scalar, "checkpoint parameter", -3.4028234663852886e38, 3.4028234663852886e38)
        restored[name] = torch.tensor(entry["values"], dtype=torch.float32).reshape(target.shape)
    trainer.model.load_state_dict(restored, strict=True)
    if trainer.parameter_hash() != value["parameter_hash"]:
        raise ValueError("checkpoint parameter hash mismatch")
    for embedding in (trainer.model.user_embedding, trainer.model.item_embedding):
        if bool(torch.count_nonzero(embedding.weight[0])):
            raise ValueError("checkpoint unknown/PAD embedding must be exactly zero")
    trainer.completed_epochs = value["completed_epochs"]
    trainer._inference_only = True
    trainer._optimizer = None
    trainer.model.eval()
    trainer._clear_cache()
    return trainer
