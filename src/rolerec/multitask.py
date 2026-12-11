"""CPU two-task ranking: shared bottom, DeepFM, DIN+MMoE and two-level PLE.

Task-specific and shared experts are learned, not claimed to guarantee absence
of negative transfer. The inputs/history obey the unchanged Day5 contract.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import integer
from .multitask_data import derive_targets
from .ranking import (RankerTrainer, _Ranker, _canonical, _config,
                      MAX_CHECKPOINT_BYTES, MAX_PARAMETERS, MAX_VOCAB)
from .two_tower import _cpu_deterministic, _read_json, _require_finite, _finite

KINDS = ("shared_bottom", "deepfm", "din_mmoe", "din_ple")


def _expert(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.ReLU())


class ExtractionLayer(nn.Module):
    """Two task streams + one shared stream, each with two private experts.

    A task gate sees only its own two experts and the two shared experts.
    The intermediate shared gate sees all six experts; the final layer has no
    unused shared output. This is the progressive connection, not two MMoEs.
    """
    def __init__(self, input_dim, output_dim, *, final=False):
        super().__init__()
        self.final = final
        self.experts = nn.ModuleList(nn.ModuleList(_expert(input_dim, output_dim) for _ in range(2))
                                     for _ in range(3))
        self.gates = nn.ModuleList([nn.Linear(input_dim, 4), nn.Linear(input_dim, 4)])
        if not final:
            self.gates.append(nn.Linear(input_dim, 6))

    def forward(self, streams):
        values = [torch.stack([expert(x) for expert in experts], dim=1)
                  for x, experts in zip(streams, self.experts)]
        outputs = []
        for task in range(2):
            available = torch.cat((values[task], values[2]), dim=1)
            weights = torch.softmax(self.gates[task](streams[task]), dim=-1)
            outputs.append((available * weights.unsqueeze(-1)).sum(1))
        if not self.final:
            weights = torch.softmax(self.gates[2](streams[2]), dim=-1)
            outputs.append((torch.cat(values, dim=1) * weights.unsqueeze(-1)).sum(1))
        return outputs


class MultiTaskModel(_Ranker):
    def __init__(self, users, items, config, kind):
        super().__init__(users, items, config, "din" if kind.startswith("din_") else "mlp")
        del self.head  # No unused single-task parameters in the optimizer.
        self.kind = kind
        d, h = config.embedding_dim, config.hidden_dim
        if kind in ("shared_bottom", "deepfm"):
            self.bottom = _expert(3 * d, h)
        elif kind == "din_mmoe":
            self.experts = nn.ModuleList(_expert(3 * d, h) for _ in range(4))
            self.gates = nn.ModuleList(nn.Linear(3 * d, 4) for _ in range(2))
        elif kind == "din_ple":
            self.extraction = nn.ModuleList((ExtractionLayer(3 * d, h), ExtractionLayer(h, h, final=True)))
        else:
            raise ValueError("unsupported multitask kind")
        self.heads = nn.ModuleList(nn.Linear(h, 1) for _ in range(2))
        if kind == "deepfm":
            self.first_order = nn.Linear(3 * d, 2)
            self.fm_scale = nn.Parameter(torch.ones(2))

    def logits(self, users, target, history, mask):
        fields = torch.stack((self.user_embedding(users), target, self.interest(target, history, mask)), dim=1)
        x = fields.flatten(1)
        if self.kind in ("shared_bottom", "deepfm"):
            hidden = [self.bottom(x)] * 2
        elif self.kind == "din_mmoe":
            experts = torch.stack([expert(x) for expert in self.experts], dim=1)
            hidden = [(experts * torch.softmax(gate(x), dim=-1).unsqueeze(-1)).sum(1)
                      for gate in self.gates]
        else:
            hidden = self.extraction[0]([x, x, x])
            hidden = self.extraction[1](hidden)
        result = torch.cat([head(h) for head, h in zip(self.heads, hidden)], dim=-1)
        if self.kind == "deepfm":
            # All pairwise field dot products, sharing the same embeddings as
            # the deep branch. First order is linear in these three fields.
            fm = .5 * (fields.sum(1).square() - fields.square().sum(1)).sum(-1)
            result = result + self.first_order(x) + fm.unsqueeze(-1) * self.fm_scale
        return result


class MultiTaskTrainer(RankerTrainer):
    def __init__(self, train_events, features, config, *, kind, observation_end,
                 horizon=604800, positive_threshold=4):
        if type(kind) is not str or kind not in KINDS:
            raise ValueError("invalid multitask model kind")
        super().__init__(train_events, features, config, model_kind="mlp", positive_threshold=positive_threshold)
        self.targets, self.target_audit = derive_targets(self._events, observation_end=observation_end,
                                                        horizon=horizon, positive_threshold=positive_threshold)
        if not self.target_audit["return_eligible"]:
            raise ValueError("no uncensored training targets")
        self.kind, self.observation_end, self.horizon = kind, observation_end, horizon
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.model = MultiTaskModel(len(self.user_ids), len(self.item_ids), config, kind).cpu()
        if sum(p.numel() for p in self.model.parameters()) > MAX_PARAMETERS:
            raise ValueError("multitask parameter bound exceeded")
        self._optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr,
                                            weight_decay=config.weight_decay, foreach=False)

    def train_epoch(self):
        if self._inference_only or self.completed_epochs >= self.config.epochs:
            raise RuntimeError("inference checkpoint or epoch budget exhausted")
        _cpu_deterministic()
        self._clear_cache()
        self.model.train()
        before = self.parameter_hash()
        generator = torch.Generator().manual_seed(self.config.seed + self.completed_epochs)
        order = torch.randperm(len(self.targets), generator=generator).tolist()
        sums, counts = [0.0, 0.0], [0, 0]
        updates = 0
        for start in range(0, len(order), self.config.batch_size):
            rows = [self.targets[i] for i in order[start:start + self.config.batch_size]]
            users = torch.tensor([self.user_to_index[r.event.user_id] for r in rows])
            targets = torch.tensor([self._feature_indices[r.event.item_id] for r in rows])
            histories, mask = self._history_tensors([self.history.prefix(r.event.user_id, r.event.timestamp) for r in rows])
            self._optimizer.zero_grad(set_to_none=True)
            target = self.model.item_vectors(self._catalog_train_indices[targets], self._features[targets])
            hist = self.model.item_vectors(self._catalog_train_indices[histories], self._features[histories])
            logits = self.model.logits(users, target, hist, mask)
            _require_finite(logits, "multitask train logits")
            labels = torch.tensor([[r.liked, r.returned or 0] for r in rows], dtype=torch.float32)
            valid = torch.tensor([[True, r.returned is not None] for r in rows])
            losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            # Fixed equal task weight. A batch with no task-two label contributes
            # zero to that term; censored rows NEVER become negative labels.
            pieces = []
            for task in range(2):
                n = int(valid[:, task].sum())
                summed = (losses[:, task] * valid[:, task]).sum()
                pieces.append(summed / max(n, 1))
                sums[task] += float(summed.detach())
                counts[task] += n
            loss = .5 * (pieces[0] + pieces[1])
            _require_finite(loss, "multitask loss")
            loss.backward()
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    _require_finite(parameter.grad, "multitask gradient")
            self._optimizer.step()
            updates += 1
        self.completed_epochs += 1
        self._clear_cache()
        return {"epoch": self.completed_epochs, "updates": updates,
                "task_losses": [s / n if n else None for s, n in zip(sums, counts)],
                "task_event_counts": counts, "task_weights": [.5, .5],
                "parameter_hash_before": before, "parameter_hash": self.parameter_hash()}

    def score_tasks(self, user_id, candidate_ids):
        integer(user_id, "user_id", 1)
        if type(candidate_ids) not in (list, tuple) or len(candidate_ids) > MAX_VOCAB:
            raise ValueError("candidates must be a bounded sequence")
        for item in candidate_ids:
            integer(item, "item_id", 1)
            if item not in self._feature_indices:
                raise ValueError("missing candidate content")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("duplicate candidates")
        self.model.eval()
        result = []
        with torch.inference_mode():
            vectors = self._vectors()
            indices, mask = self._history_tensors([self.history.frozen(user_id)])
            hist = vectors[indices]
            for start in range(0, len(candidate_ids), self.config.score_batch_size):
                items = candidate_ids[start:start + self.config.score_batch_size]
                target = vectors[torch.tensor([self._feature_indices[item] for item in items])]
                users = torch.full((len(items),), self.user_to_index.get(user_id, 0), dtype=torch.long)
                logits = self.model.logits(users, target, hist.expand(len(items), -1, -1), mask.expand(len(items), -1))
                _require_finite(logits, "multitask scores")
                result.extend(logits.tolist())
        return result

    def score(self, user_id, candidate_ids):
        return [row[0] for row in self.score_tasks(user_id, candidate_ids)]

    def score_pairs_tasks(self, user_ids, item_ids):
        if len(user_ids) != len(item_ids):
            raise ValueError("pair lengths differ")
        grouped = {}
        for user, item in zip(user_ids, item_ids):
            integer(user, "user_id", 1)
            integer(item, "item_id", 1)
            grouped.setdefault(user, {})[item] = None
        for user, items in grouped.items():
            items.update(zip(items, self.score_tasks(user, list(items))))
        return [grouped[u][i] for u, i in zip(user_ids, item_ids)]

    def metadata(self):
        result = super().metadata()
        result.update(model_kind=self.kind, training_labels=["observed_rating_ge_threshold", "later_retained_rating_within_horizon"],
                      target_audit=self.target_audit, task_weights=[.5, .5], ple_layers=2 if self.kind == "din_ple" else 0,
                      interest="signed_unnormalized_DIN" if self.kind.startswith("din_") else "masked_mean",
                      test_labels_used_for_training=False)
        return result

    def save(self, path):
        value = {"format": "rolerec_multitask_json_v1", "config": asdict(self.config), "kind": self.kind,
                 "observation_end": self.observation_end, "horizon": self.horizon,
                 "positive_threshold": self.positive_threshold, "train_events_sha256": self.train_events_sha256,
                 "item_features_sha256": self.item_features_sha256, "targets_sha256": self.target_audit["targets_sha256"],
                 "completed_epochs": self.completed_epochs, "parameter_hash": self.parameter_hash(),
                 "state_dict": {name: {"shape": list(t.shape), "values": t.detach().flatten().tolist()}
                                for name, t in self.model.state_dict().items()}}
        value["checkpoint_sha256"] = hashlib.sha256(_canonical(value)).hexdigest()
        encoded = _canonical(value) + b"\n"
        if len(encoded) > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint too large")
        with Path(path).open("xb") as stream:
            stream.write(encoded)


def load_multitask(path, train_events, features):
    value = _read_json(path, MAX_CHECKPOINT_BYTES)
    keys = {"format", "config", "kind", "observation_end", "horizon", "positive_threshold",
            "train_events_sha256", "item_features_sha256", "targets_sha256", "completed_epochs",
            "parameter_hash", "state_dict", "checkpoint_sha256"}
    if type(value) is not dict or set(value) != keys or value["format"] != "rolerec_multitask_json_v1":
        raise ValueError("invalid multitask checkpoint schema")
    payload = {k: v for k, v in value.items() if k != "checkpoint_sha256"}
    if hashlib.sha256(_canonical(payload)).hexdigest() != value["checkpoint_sha256"]:
        raise ValueError("checkpoint digest mismatch")
    trainer = MultiTaskTrainer(train_events, features, _config(value["config"]), kind=value["kind"],
                               observation_end=value["observation_end"], horizon=value["horizon"],
                               positive_threshold=value["positive_threshold"])
    for key in ("train_events_sha256", "item_features_sha256"):
        if value[key] != getattr(trainer, key):
            raise ValueError("checkpoint inputs differ")
    if value["targets_sha256"] != trainer.target_audit["targets_sha256"]:
        raise ValueError("checkpoint targets differ")
    integer(value["completed_epochs"], "completed_epochs", 0, trainer.config.epochs)
    expected = trainer.model.state_dict()
    if type(value["state_dict"]) is not dict or set(value["state_dict"]) != set(expected):
        raise ValueError("checkpoint parameter names differ")
    restored = {}
    for name, target in expected.items():
        entry = value["state_dict"][name]
        if (type(entry) is not dict or set(entry) != {"shape", "values"}
                or _canonical(entry["shape"]) != _canonical(list(target.shape))
                or type(entry["values"]) is not list or len(entry["values"]) != target.numel()):
            raise ValueError("checkpoint tensor mismatch")
        for scalar in entry["values"]:
            _finite(scalar, "parameter", -3.4028234663852886e38, 3.4028234663852886e38)
        restored[name] = torch.tensor(entry["values"], dtype=torch.float32).reshape(target.shape)
    trainer.model.load_state_dict(restored)
    if trainer.parameter_hash() != value["parameter_hash"]:
        raise ValueError("parameter digest mismatch")
    if any(bool(torch.count_nonzero(emb.weight[0])) for emb in (trainer.model.user_embedding, trainer.model.item_embedding)):
        raise ValueError("nonzero padding/unknown embedding")
    trainer.completed_epochs = value["completed_epochs"]
    trainer._inference_only, trainer._optimizer = True, None
    trainer._clear_cache()
    return trainer


class FusionScorer:
    """Predeclared arithmetic mean of task probabilities; no test-fitted weight."""
    def __init__(self, trainer):
        self.trainer = trainer

    def score(self, user_id, candidate_ids):
        def sigmoid(z):
            return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
        return [.5 * (sigmoid(a) + sigmoid(b)) for a, b in self.trainer.score_tasks(user_id, candidate_ids)]
