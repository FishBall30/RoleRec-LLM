"""Small causal SASRec-style ID sequence retriever, fitted on real train prefixes.

This is an explicit variant: right padding, two pre-LN Transformer blocks and
one positive/negative loss per strict-time prefix, rather than paper-identical
all-position optimization. Held-out events never enter histories or vocabulary.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import integer
from .ranking_data import PositiveHistoryIndex, ordered_unique_events
from .two_tower import _require_finite, _cpu_deterministic


@dataclass(frozen=True)
class SequenceConfig:
    dim: int = 32
    length: int = 20
    heads: int = 2
    blocks: int = 2
    dropout: float = .1
    batch_size: int = 256
    epochs: int = 5
    lr: float = .001
    weight_decay: float = .0001
    seed: int = 20261206

    def __post_init__(self):
        for key, bound in [('dim', 128), ('length', 100), ('heads', 8), ('blocks', 4), ('batch_size', 1024), ('epochs', 50)]:
            integer(getattr(self, key), key, 1, bound)
        integer(self.seed, 'seed', 0, 2**32 - 1)
        if self.dim % self.heads or type(self.dropout) not in (float, int) or not 0 <= self.dropout < 1:
            raise ValueError('invalid attention dimensions/dropout')
        if type(self.lr) not in (float, int) or not 0 < self.lr <= 1 or type(self.weight_decay) not in (float, int) or not 0 <= self.weight_decay <= 1:
            raise ValueError('invalid optimizer configuration')


class SequenceModel(nn.Module):
    def __init__(self, count, config):
        super().__init__()
        self.items = nn.Embedding(count + 1, config.dim, padding_idx=0)
        self.positions = nn.Embedding(config.length, config.dim)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(config.dim, config.heads,
            dim_feedforward=config.dim * 2, dropout=config.dropout, activation='relu',
            batch_first=True, norm_first=True) for _ in range(config.blocks)])
        self.norm = nn.LayerNorm(config.dim)

    def forward(self, sequences):
        if sequences.ndim != 2 or sequences.shape[1] < 1:
            raise ValueError('sequences must be a nonempty two-dimensional tensor')
        mask = sequences == 0
        if bool(mask[:, 0].any()) or bool((mask[:, :-1] & ~mask[:, 1:]).any()):
            raise ValueError('sequence rows must be nonempty and right padded')
        length = sequences.shape[1]
        x = self.drop(self.items(sequences) + self.positions(torch.arange(length))[None, :, :])
        x = x.masked_fill(mask[:, :, None], 0)
        causal = torch.ones((length, length), dtype=torch.bool).triu(1)
        for block in self.blocks:
            x = block(x, src_mask=causal, src_key_padding_mask=mask).masked_fill(mask[:, :, None], 0)
        x = self.norm(x)
        lengths = (~mask).sum(dim=1)
        return x[torch.arange(len(x)), lengths - 1]


class SequenceTrainer:
    def __init__(self, train_events, threshold=4, config=SequenceConfig()):
        if type(config) is not SequenceConfig:
            raise ValueError('expected SequenceConfig')
        _cpu_deterministic()
        self.config, self.threshold = config, integer(threshold, 'threshold', 1, 5)
        events = ordered_unique_events(train_events)
        self.history = PositiveHistoryIndex(events, threshold, config.length)
        positives = [e for e in events if e.rating >= threshold]
        self.positive_counts = dict(Counter(e.item_id for e in positives))
        self.item_ids = sorted(self.positive_counts)
        if not self.item_ids:
            raise ValueError('sequence training needs positive items')
        self.item_to_index = {item: i + 1 for i, item in enumerate(self.item_ids)}
        self.user_ids = sorted({e.user_id for e in positives})
        self.user_index = {user: i for i, user in enumerate(self.user_ids)}
        self.known = torch.zeros((len(self.user_ids), len(self.item_ids) + 1), dtype=torch.bool)
        for e in positives:
            self.known[self.user_index[e.user_id], self.item_to_index[e.item_id]] = True
        sequences, targets, users = [], [], []
        skipped_empty = skipped_no_negative = 0
        for e in positives:
            prefix = self.history.prefix(e.user_id, e.timestamp)
            if not prefix:
                skipped_empty += 1
                continue
            user = self.user_index[e.user_id]
            if int(self.known[user].sum()) == len(self.item_ids):
                skipped_no_negative += 1
                continue
            sequences.append(self.encode(prefix))
            targets.append(self.item_to_index[e.item_id]); users.append(user)
        if not sequences:
            raise ValueError('no strict-time sequence training examples with an eligible negative')
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.users = torch.tensor(users, dtype=torch.long)
        self.counts = {'positive_events': len(positives), 'training_prefixes': len(sequences),
                       'excluded_empty_prefix': skipped_empty, 'excluded_no_negative_item': skipped_no_negative}
        with torch.random.fork_rng():
            torch.manual_seed(config.seed)
            self.model = SequenceModel(len(self.item_ids), config)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay, foreach=False)
        self.completed_epochs = 0
        self._last_user = None; self._last_scores = None
        self.inference_only = False

    def encode(self, items):
        values = [self.item_to_index[item] for item in items[-self.config.length:]]
        return values + [0] * (self.config.length - len(values))

    def parameter_hash(self):
        digest = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            _require_finite(tensor, name)
            digest.update(json.dumps([name, list(tensor.shape)]).encode())
            digest.update(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def train_epoch(self):
        if self.inference_only or self.completed_epochs >= self.config.epochs:
            raise RuntimeError('sequence epoch budget exhausted or inference-only checkpoint')
        generator = torch.Generator().manual_seed(self.config.seed + self.completed_epochs)
        order = torch.randperm(len(self.targets), generator=generator)
        self.model.train(); self._last_user = None
        total, updates, fallback_samples = 0., 0, 0
        with torch.random.fork_rng():
            torch.manual_seed(self.config.seed + self.completed_epochs)
            for offset in range(0, len(order), self.config.batch_size):
                take = order[offset:offset + self.config.batch_size]
                users = self.users[take]
                negatives = torch.randint(1, len(self.item_ids) + 1, (len(take),), generator=generator)
                for attempt in range(10):
                    bad = self.known[users, negatives]
                    if not bool(bad.any()):
                        break
                    negatives[bad] = torch.randint(1, len(self.item_ids) + 1, (int(bad.sum()),), generator=generator)
                bad = self.known[users, negatives]
                for row in torch.where(bad)[0].tolist():
                    allowed = torch.where(~self.known[users[row], 1:])[0] + 1
                    negatives[row] = allowed[int(torch.randint(len(allowed), (1,), generator=generator))]
                    fallback_samples += 1
                self.optimizer.zero_grad(set_to_none=True)
                context = self.model(self.sequences[take])
                positive_logits = (context * self.model.items(self.targets[take])).sum(-1)
                negative_logits = (context * self.model.items(negatives)).sum(-1)
                loss = F.softplus(-positive_logits).mean() + F.softplus(negative_logits).mean()
                _require_finite(loss, 'sequence loss')
                loss.backward()
                for p in self.model.parameters():
                    if p.grad is not None:
                        _require_finite(p.grad, 'sequence gradient')
                self.optimizer.step()
                total += float(loss.detach()) * len(take); updates += 1
        self.completed_epochs += 1
        return {'epoch': self.completed_epochs, 'loss': total / len(order), 'updates': updates,
                'training_prefixes': len(order), 'negative_fallback_draws': fallback_samples,
                'parameter_hash': self.parameter_hash()}

    def score(self, user_id, candidate_ids):
        integer(user_id, 'user_id', 1)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError('duplicate candidate')
        for item in candidate_ids:
            integer(item, 'candidate', 1)
        prefix = self.history.frozen(user_id)
        if not prefix:
            return [float(self.positive_counts.get(item, 0)) for item in candidate_ids]
        self.model.eval()
        if self._last_user != user_id:
            with torch.inference_mode():
                vector = self.model(torch.tensor([self.encode(prefix)]))[0]
                values = self.model.items.weight[1:] @ vector
                _require_finite(values, 'sequence score')
                self._last_scores = values.tolist(); self._last_user = user_id
        return [self._last_scores[self.item_to_index[item] - 1] if item in self.item_to_index else -1e9 for item in candidate_ids]

    def metadata(self):
        return {'architecture': 'SASRec_style_two_causal_preLN_Transformer_blocks', 'config': asdict(self.config),
                'history': self.history.metadata(), 'counts': self.counts, 'completed_epochs': self.completed_epochs,
                'parameter_hash': self.parameter_hash(), 'parameter_count': sum(p.numel() for p in self.model.parameters()),
                'negative_sampling': 'uniform_train_item_ids_excluding_all_user_train_positives',
                'training_loss': 'one_positive_and_one_negative_BCE_per_strict_time_prefix',
                'padding': 'right_zero', 'empty_history_policy': 'train_positive_popularity',
                'unknown_item_score': -1e9, 'paper_identical_reproduction': False}

    def save(self, path):
        payload = {'schema_version': 1, 'config': asdict(self.config), 'threshold': self.threshold,
                   'train_sha256': self.history.metadata()['train_events_sha256'],
                   'completed_epochs': self.completed_epochs, 'parameter_hash': self.parameter_hash(),
                   'state': {key: value.detach().tolist() for key, value in self.model.state_dict().items()}}
        with Path(path).open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, sort_keys=True, separators=(',', ':'), allow_nan=False)


def load_sequence(path, train_events):
    path = Path(path)
    if not 0 < path.stat().st_size < 128 * 1024 * 1024:
        raise ValueError('invalid sequence checkpoint size')
    from .two_tower import _read_json
    value = _read_json(path, 128 * 1024 * 1024)
    if set(value) != {'schema_version','config','threshold','train_sha256','completed_epochs','parameter_hash','state'} or value['schema_version'] != 1:
        raise ValueError('unsupported sequence checkpoint')
    model = SequenceTrainer(train_events, value['threshold'], SequenceConfig(**value['config']))
    if model.history.metadata()['train_events_sha256'] != value['train_sha256']:
        raise ValueError('sequence checkpoint train input mismatch')
    current = model.model.state_dict()
    if set(current) != set(value['state']):
        raise ValueError('sequence tensor names mismatch')
    restored = {}
    for key, tensor in current.items():
        array = torch.tensor(value['state'][key], dtype=tensor.dtype)
        if array.shape != tensor.shape:
            raise ValueError('sequence tensor shape mismatch')
        _require_finite(array, key); restored[key] = array
    model.model.load_state_dict(restored)
    if model.parameter_hash() != value['parameter_hash'] or bool(model.model.items.weight[0].any()):
        raise ValueError('sequence parameter digest/PAD mismatch')
    model.completed_epochs = integer(value['completed_epochs'], 'completed_epochs', 1, model.config.epochs)
    model.inference_only = True
    return model
