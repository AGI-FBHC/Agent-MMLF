from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)


def pinball_loss(predictions, targets, quantile_levels=DEFAULT_QUANTILES, reduction='mean'):
    """Compute the Pinball loss for monotone quantile forecasts."""
    levels = torch.as_tensor(quantile_levels, dtype=predictions.dtype, device=predictions.device)
    levels = levels.view(*([1] * (predictions.ndim - 1)), -1)
    errors = targets - predictions
    losses = torch.maximum(levels * errors, (levels - 1.0) * errors)
    if reduction == 'none':
        return losses
    if reduction == 'sum':
        return losses.sum()
    return losses.mean()


def select_median_prediction(predictions, quantile_levels=DEFAULT_QUANTILES):
    """Return the median channel from a point or quantile forecast."""
    if predictions.ndim == 2:
        return predictions.unsqueeze(-1)
    if predictions.size(-1) == 1:
        return predictions
    median_index = min(range(len(quantile_levels)), key=lambda i: abs(quantile_levels[i] - 0.5))
    return predictions[..., median_index:median_index + 1]


class MMLFLoss(nn.Module):
    """Joint median MSE and Pinball loss for MMLF forecasts."""

    def __init__(self, quantile_levels=DEFAULT_QUANTILES, pinball_weight=0.2):
        super().__init__()
        self.quantile_levels = tuple(float(level) for level in quantile_levels)
        self.pinball_weight = float(pinball_weight)
        self.mse = nn.MSELoss()

    def forward(self, predictions, targets):
        median = select_median_prediction(predictions, self.quantile_levels)
        point_loss = self.mse(median, targets)
        if predictions.ndim < 3 or predictions.size(-1) == 1:
            return point_loss
        if predictions.size(-1) != len(self.quantile_levels):
            raise ValueError(
                f'expected {len(self.quantile_levels)} quantiles, got {predictions.size(-1)}'
            )
        return point_loss + self.pinball_weight * pinball_loss(
            predictions, targets, self.quantile_levels,
        )


def semantic_behavior_alignment_loss(semantic_nodes, behavior_nodes, temperature=0.1):
    """InfoNCE alignment between semantic and load-behavior node embeddings."""
    if semantic_nodes is None or behavior_nodes is None:
        return semantic_nodes.new_tensor(0.0)
    semantic = F.normalize(semantic_nodes, dim=-1)
    behavior = F.normalize(behavior_nodes, dim=-1)
    logits = torch.einsum('bnd,bmd->bnm', semantic, behavior) / float(temperature)
    labels = torch.arange(logits.size(1), device=logits.device).unsqueeze(0).expand(logits.size(0), -1)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
