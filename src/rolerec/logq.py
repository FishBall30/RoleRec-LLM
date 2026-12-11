"""Marginal batch-inclusion LogQ ablation, not an unbiased masked-loss claim.

Uniformly shuffled positive events are sampled without replacement. q is the
marginal probability that an item appears in a batch of B events. Known-positive
masking and conditioning on the row's positive alter the effective distribution;
therefore this correction is a declared approximation and must be measured.
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from .content_two_tower import ContentTrainer
from .data import integer
from .two_tower import _cpu_deterministic, _require_finite, in_batch_mask


def inclusion_probability(population: int, frequency: int, batch_size: int) -> float:
    integer(population, "population", 1)
    integer(frequency, "frequency", 1, population)
    integer(batch_size, "batch_size", 1, population)
    if batch_size > population - frequency:
        return 1.0
    log_absent = math.fsum(math.log1p(-frequency / (population - offset))
                          for offset in range(batch_size))
    return -math.expm1(log_absent)


class LogQContentTrainer(ContentTrainer):
    def train_epoch(self):
        if self._inference_only or self.completed_epochs >= self.config.epochs:
            raise RuntimeError("training unavailable or configured budget exhausted")
        self._verify_frozen_features()
        _cpu_deterministic()
        self._clear_cache()
        self.model.train()
        generator = torch.Generator().manual_seed(self.config.seed + self.completed_epochs)
        order = torch.randperm(len(self._train_pairs), generator=generator)
        weighted_loss = 0.0
        updates = masked = available = no_negatives = skipped = batches = 0
        log_probabilities = {}
        for offset in range(0, len(order), self.config.batch_size):
            pairs = self._train_pairs[order[offset:offset + self.config.batch_size]]
            users, items = pairs[:, 0], pairs[:, 1]
            size = len(pairs)
            if size not in log_probabilities:
                log_probabilities[size] = torch.tensor([
                    math.log(inclusion_probability(len(order), self.positive_counts[item], size))
                    for item in self.item_ids], dtype=torch.float32)
            mask = in_batch_mask(self._positive_matrix, users, items)
            masked_count = int(mask.sum())
            negative_count = size * (size - 1) - masked_count
            masked += masked_count
            available += negative_count
            no_negatives += int((mask.sum(dim=1) == size - 1).sum())
            batches += 1
            if negative_count == 0:
                skipped += 1
                continue
            self._optimizer.zero_grad(set_to_none=True)
            similarities = self.model["user"](users) @ self.model["item"](items).T
            logits = similarities / self.config.temperature - log_probabilities[size][items][None, :]
            _require_finite(logits, "LogQ logits before mask")
            loss = F.cross_entropy(logits.masked_fill(mask, float("-inf")), torch.arange(size))
            _require_finite(loss, "LogQ loss")
            loss.backward()
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    _require_finite(parameter.grad, "gradient")
            self._optimizer.step()
            weighted_loss += float(loss.detach()) * size
            updates += 1
        self.completed_epochs += 1
        self._verify_frozen_features()
        return {"epoch": self.completed_epochs, "loss": weighted_loss / len(order),
                "updates": updates, "positive_events": len(order), "batches": batches,
                "masked_negative_pairs": masked, "unmasked_negative_pairs": available,
                "rows_without_negatives": no_negatives, "skipped_batches": skipped,
                "parameter_hash": self.parameter_hash(), "logq_correction": True,
                "q_definition": "marginal_item_inclusion_without_replacement",
                "unbiased_full_softmax_claim": False}

    def metadata(self):
        result = super().metadata()
        result.update(logq_correction=True, q_definition="marginal_batch_inclusion",
                      training_objective="masked_diagonal_CE_of_similarity_over_temperature_minus_log_q",
                      unbiased_full_softmax_claim=False)
        return result
