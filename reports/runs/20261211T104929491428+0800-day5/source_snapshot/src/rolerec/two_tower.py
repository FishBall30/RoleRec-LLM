"""Train-only ID two-tower retrieval on CPU; checkpoints are strict JSON.

No validation/test events or target item are accepted by the training/scoring
interfaces. Checkpoints contain user/item IDs and must remain local for real data.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import struct

import torch
from torch import nn
from torch.nn import functional as F

from .data import Rating, integer

MAX_EVENTS = 2_000_000
MAX_VOCAB = 100_000
MAX_MASK_ENTRIES = 100_000_000
MAX_CHECKPOINT_BYTES = 128 * 1024 * 1024
MAX_PARAMETERS = 4_000_000


def _finite(value, name, minimum, maximum, *, open_min=False):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if (not finite
            or not (minimum < value <= maximum if open_min else minimum <= value <= maximum)):
        raise ValueError(f"{name} must be finite and within the supported bounds")


@dataclass(frozen=True, slots=True)
class TrainConfig:
    dim: int = 32
    hidden_dim: int = 64
    batch_size: int = 256
    epochs: int = 5
    lr: float = 0.001
    weight_decay: float = 0.0001
    temperature: float = 0.1
    seed: int = 20261206

    def __post_init__(self):
        for name, maximum in (("dim", 512), ("hidden_dim", 1024), ("batch_size", 4096), ("epochs", 100)):
            integer(getattr(self, name), name, 1, maximum)
        integer(self.seed, "seed", 0, 2**32 - 1)
        _finite(self.lr, "lr", 0, 1, open_min=True)
        _finite(self.weight_decay, "weight_decay", 0, 1)
        _finite(self.temperature, "temperature", 0.0001, 100)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _read_json(path, maximum):
    path = Path(path)
    if not 0 < path.stat().st_size <= maximum:
        raise ValueError("JSON file is empty or exceeds the supported size")
    def constant(value):
        raise ValueError("non-standard JSON constant: " + value)
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_pairs, parse_constant=constant)


def _config(value):
    allowed = {field.name for field in fields(TrainConfig)}
    if type(value) is not dict or not set(value).issubset(allowed):
        raise ValueError("training config contains unsupported fields")
    return TrainConfig(**value)


def load_train_config(path) -> TrainConfig:
    return _config(_read_json(path, 64 * 1024))


def _cpu_deterministic():
    # Explicit process-wide settings, applied when creating/running a trainer.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class _Tower(nn.Module):
    def __init__(self, count, config):
        super().__init__()
        self.embedding = nn.Embedding(count, config.dim, dtype=torch.float32)
        self.projection = nn.Sequential(nn.Linear(config.dim, config.hidden_dim, dtype=torch.float32), nn.ReLU(),
                                        nn.Linear(config.hidden_dim, config.dim, dtype=torch.float32))

    def forward(self, indices):
        return F.normalize(self.projection(self.embedding(indices)), p=2, dim=-1, eps=1e-12)


def _model(user_count, item_count, config):
    parameters = (user_count + item_count) * config.dim + 4 * config.dim * config.hidden_dim + 2 * (config.dim + config.hidden_dim)
    if parameters > MAX_PARAMETERS:
        raise ValueError("model parameter count exceeds bound")
    # Avoid consuming another experiment's global RNG stream during initialization.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        return nn.ModuleDict({"user": _Tower(user_count, config), "item": _Tower(item_count, config)}).cpu()


def _require_finite(tensor, name):
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(f"non-finite {name}")


def in_batch_mask(positive_matrix, user_indices, item_indices):
    """True means excluded negative; retain each event's diagonal positive.

    Every known training positive for a row user is masked off-diagonal,
    including a repeated target item in a different batch column.
    """
    mask = positive_matrix[user_indices[:, None], item_indices[None, :]].clone()
    mask.fill_diagonal_(False)
    return mask


class Trainer:
    def __init__(self, train_events, positive_threshold, config: TrainConfig):
        if type(config) is not TrainConfig:
            raise ValueError("config must be TrainConfig")
        integer(positive_threshold, "positive_threshold", 1, 5)
        events, identities = [], set()
        for event in train_events:
            if not isinstance(event, Rating):
                raise ValueError("train_events must contain Rating objects")
            if event.event_id in identities:
                raise ValueError("duplicate training event_id")
            identities.add(event.event_id)
            events.append(event)
            if len(events) > MAX_EVENTS:
                raise ValueError("training event count exceeds bound")
        positives = [e for e in events if e.rating >= positive_threshold]
        if not positives:
            raise ValueError("training requires at least one positive event")
        # Canonical ordering makes the seeded shuffle independent of input row order.
        positives.sort(key=lambda e: (e.timestamp, e.user_id, e.item_id, e.event_id))
        self.config, self.positive_threshold = config, positive_threshold
        self.user_ids = sorted({e.user_id for e in positives})
        self.item_ids = sorted({e.item_id for e in positives})
        if (max(len(self.user_ids), len(self.item_ids)) > MAX_VOCAB
                or len(self.user_ids) * len(self.item_ids) > MAX_MASK_ENTRIES):
            raise ValueError("training vocabulary/dense positive mask exceeds bound")
        self.user_to_index = {value: index for index, value in enumerate(self.user_ids)}
        self.item_to_index = {value: index for index, value in enumerate(self.item_ids)}
        self.positive_counts = dict(Counter(e.item_id for e in positives))
        self.training_counts = {"train_events": len(events), "positive_events": len(positives),
            "positive_pairs": len({(e.user_id, e.item_id) for e in positives}),
            "users_with_any_train_event": len({e.user_id for e in events})}
        self.completed_epochs = 0
        self._inference_only = False
        _cpu_deterministic()
        self.model = _model(len(self.user_ids), len(self.item_ids), config)
        self._train_pairs = torch.tensor([(self.user_to_index[e.user_id], self.item_to_index[e.item_id])
                                          for e in positives], dtype=torch.long, device="cpu")
        self._positive_matrix = torch.zeros((len(self.user_ids), len(self.item_ids)), dtype=torch.bool)
        self._positive_matrix[self._train_pairs[:, 0], self._train_pairs[:, 1]] = True
        self._optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr,
                                            weight_decay=config.weight_decay, foreach=False)
        self._clear_cache()

    def _clear_cache(self):
        self._item_vectors = None
        self._last_user = None
        self._last_user_scores = None

    def parameter_hash(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            _require_finite(tensor, "parameter")
            digest.update(json.dumps([name, list(tensor.shape), "float32"], separators=(",", ":")).encode())
            values = tensor.detach().cpu().reshape(-1).tolist()
            digest.update(struct.pack(f"<{len(values)}f", *values))
        return digest.hexdigest()

    def train_epoch(self) -> dict:
        if self._inference_only:
            raise RuntimeError("JSON checkpoint supports inference, not optimizer resumption")
        if self.completed_epochs >= self.config.epochs:
            raise RuntimeError("configured epoch budget exhausted")
        _cpu_deterministic()
        self._clear_cache()
        self.model.train()
        for parameter in self.model.parameters():
            _require_finite(parameter, "parameter before epoch")
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed + self.completed_epochs)
        order = torch.randperm(len(self._train_pairs), generator=generator)
        weighted_loss = 0.0
        updates = masked = available = no_negatives = skipped = batches = 0
        for offset in range(0, len(order), self.config.batch_size):
            pairs = self._train_pairs[order[offset:offset + self.config.batch_size]]
            users, items = pairs[:, 0], pairs[:, 1]
            size = len(pairs)
            mask = in_batch_mask(self._positive_matrix, users, items)
            masked_count = int(mask.sum())
            negative_count = size * (size - 1) - masked_count
            masked += masked_count
            available += negative_count
            no_negatives += int((mask.sum(dim=1) == size - 1).sum())
            batches += 1
            if negative_count == 0:
                # No contrastive information; do not report AdamW decay as learning.
                skipped += 1
                continue
            self._optimizer.zero_grad(set_to_none=True)
            logits = self.model["user"](users) @ self.model["item"](items).T
            _require_finite(logits, "similarity")
            logits = (logits / self.config.temperature).masked_fill(mask, float("-inf"))
            loss = F.cross_entropy(logits, torch.arange(size))
            _require_finite(loss, "loss")
            loss.backward()
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    _require_finite(parameter.grad, "gradient")
            self._optimizer.step()
            for parameter in self.model.parameters():
                _require_finite(parameter, "parameter after update")
            weighted_loss += float(loss.detach()) * size
            updates += 1
        self.completed_epochs += 1
        return {"epoch": self.completed_epochs, "loss": weighted_loss / len(order), "updates": updates,
                "positive_events": len(order), "batches": batches, "masked_negative_pairs": masked,
                "unmasked_negative_pairs": available, "rows_without_negatives": no_negatives,
                "skipped_batches": skipped, "parameter_hash": self.parameter_hash()}

    def score(self, user_id, candidate_ids) -> list[float]:
        integer(user_id, "user_id", 1)
        if not isinstance(candidate_ids, (list, tuple)) or len(candidate_ids) > MAX_VOCAB:
            raise ValueError("candidate_ids must be a bounded list/tuple")
        for item in candidate_ids:
            integer(item, "candidate item_id", 1)
        if user_id not in self.user_to_index:
            return [float(self.positive_counts.get(item, 0)) for item in candidate_ids]
        if not candidate_ids:
            return []
        self.model.eval()
        with torch.inference_mode():
            if self._item_vectors is None:
                self._item_vectors = self.model["item"](torch.arange(len(self.item_ids)))
                _require_finite(self._item_vectors, "item vector")
            if self._last_user != user_id:
                user = self.model["user"](torch.tensor([self.user_to_index[user_id]], dtype=torch.long))[0]
                scores = self._item_vectors @ user
                _require_finite(scores, "score")
                self._last_user_scores = scores.clamp(-1, 1).tolist()
                self._last_user = user_id
            return [self._last_user_scores[self.item_to_index[item]] if item in self.item_to_index else -2.0
                    for item in candidate_ids]

    def metadata(self) -> dict:
        return {"architecture": "separate_id_embedding_linear_relu_linear_l2_normalized_towers",
                "training_config": asdict(self.config), "positive_threshold": self.positive_threshold,
                **self.training_counts, "users_with_positive_embedding": len(self.user_ids),
                "items_with_positive_embedding": len(self.item_ids), "completed_epochs": self.completed_epochs,
                "parameter_hash": self.parameter_hash(), "device": "cpu", "torch_threads": torch.get_num_threads(),
                "torch_version": torch.__version__, "inference_only": self._inference_only,
                "cold_user_policy": "train_positive_event_frequency", "unknown_item_known_user_score": -2.0,
                "negative_mask": "all_train_positive_items_off_diagonal_including_duplicate_batch_items",
                "batches_without_negatives": "skip_optimizer_step_and_count_zero_loss; no_decay_only_learning_claim",
                "logq_correction": False}

    def save(self, path):
        state = {name: {"shape": list(tensor.shape), "dtype": "float32",
                         "values": tensor.detach().cpu().reshape(-1).tolist()}
                 for name, tensor in self.model.state_dict().items()}
        checkpoint = {"format": "rolerec_two_tower_json", "schema_version": 1, "config": asdict(self.config),
            "positive_threshold": self.positive_threshold, "user_ids": self.user_ids, "item_ids": self.item_ids,
            "positive_counts": [self.positive_counts[item] for item in self.item_ids],
            "training_counts": self.training_counts, "completed_epochs": self.completed_epochs,
            "state_dict": state, "parameter_hash": self.parameter_hash()}
        encoded = json.dumps(checkpoint, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        if len(encoded.encode("utf-8")) > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint exceeds size bound")
        with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)


def load(path) -> Trainer:
    """Load a finite, shape-checked JSON inference checkpoint; never use pickle."""
    value = _read_json(path, MAX_CHECKPOINT_BYTES)
    expected = {"format", "schema_version", "config", "positive_threshold", "user_ids", "item_ids",
                "positive_counts", "training_counts", "completed_epochs", "state_dict", "parameter_hash"}
    if (type(value) is not dict or set(value) != expected or value["format"] != "rolerec_two_tower_json"
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise ValueError("unsupported checkpoint format")
    config = _config(value["config"])
    if set(value["config"]) != {field.name for field in fields(TrainConfig)}:
        raise ValueError("checkpoint config must be complete")
    integer(value["positive_threshold"], "positive_threshold", 1, 5)
    integer(value["completed_epochs"], "completed_epochs", 0, config.epochs)
    for key in ("user_ids", "item_ids"):
        ids = value[key]
        if type(ids) is not list or not 1 <= len(ids) <= MAX_VOCAB:
            raise ValueError("invalid checkpoint vocabulary")
        for identity in ids:
            integer(identity, "vocabulary ID", 1)
        if ids != sorted(set(ids)):
            raise ValueError("vocabulary must be sorted and unique")
    if len(value["user_ids"]) * len(value["item_ids"]) > MAX_MASK_ENTRIES:
        raise ValueError("checkpoint vocabulary exceeds bound")
    counts = value["training_counts"]
    keys = {"train_events", "positive_events", "positive_pairs", "users_with_any_train_event"}
    if type(counts) is not dict or set(counts) != keys:
        raise ValueError("invalid training counts")
    for name, count in counts.items():
        integer(count, name, 1, MAX_EVENTS)
    frequencies = value["positive_counts"]
    if type(frequencies) is not list or len(frequencies) != len(value["item_ids"]):
        raise ValueError("invalid positive frequency table")
    for frequency in frequencies:
        integer(frequency, "positive frequency", 1, MAX_EVENTS)
    if (sum(frequencies) != counts["positive_events"]
            or not max(len(value["user_ids"]), len(value["item_ids"])) <= counts["positive_pairs"] <= counts["positive_events"] <= counts["train_events"]
            or not len(value["user_ids"]) <= counts["users_with_any_train_event"] <= counts["train_events"]):
        raise ValueError("inconsistent checkpoint counts")
    _cpu_deterministic()
    trainer = Trainer.__new__(Trainer)
    trainer.config, trainer.positive_threshold = config, value["positive_threshold"]
    trainer.user_ids, trainer.item_ids = value["user_ids"], value["item_ids"]
    trainer.user_to_index = {identity: i for i, identity in enumerate(trainer.user_ids)}
    trainer.item_to_index = {identity: i for i, identity in enumerate(trainer.item_ids)}
    trainer.positive_counts = dict(zip(trainer.item_ids, frequencies))
    trainer.training_counts, trainer.completed_epochs = counts, value["completed_epochs"]
    trainer.model = _model(len(trainer.user_ids), len(trainer.item_ids), config)
    state = value["state_dict"]
    template = trainer.model.state_dict()
    if type(state) is not dict or set(state) != set(template):
        raise ValueError("state_dict has missing or unexpected tensors")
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
        _require_finite(tensor, "loaded parameter")
        restored[name] = tensor
    trainer.model.load_state_dict(restored, strict=True)
    if type(value["parameter_hash"]) is not str or trainer.parameter_hash() != value["parameter_hash"]:
        raise ValueError("checkpoint parameter hash mismatch")
    trainer._inference_only = True
    trainer._optimizer = trainer._train_pairs = trainer._positive_matrix = None
    trainer._clear_cache()
    return trainer
