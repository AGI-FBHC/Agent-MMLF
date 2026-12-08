from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalLoadLearning(nn.Module):
    """Multi-kernel temporal branch for local and periodic patterns."""

    def __init__(self, in_channels, out_channels, kernels=(3, 5, 7), dropout=0.2):
        super().__init__()
        branch_channels = max(1, out_channels // len(kernels))
        channels = [branch_channels] * len(kernels)
        channels[-1] += out_channels - sum(channels)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, channel, kernel_size=kernel, padding=kernel // 2)
            for kernel, channel in zip(kernels, channels)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_t = x.transpose(1, 2)
        outputs = [F.relu(conv(x_t)) for conv in self.convs]
        return self.dropout(torch.cat(outputs, dim=1)).transpose(1, 2)


class SpatialLoadLearning(nn.Module):
    """Position-wise feature interaction branch."""

    def __init__(self, in_channels, out_channels, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, out_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * 2, out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class MonotonicQuantileHead(nn.Module):
    """Predict monotone quantiles without quantile crossing.

    The default quantile order is [0.05, 0.10, 0.50, 0.90, 0.95].  The head
    predicts a median and non-negative increments around it.
    """

    def __init__(self, in_features, quantile_levels=(0.05, 0.10, 0.50, 0.90, 0.95)):
        super().__init__()
        self.quantile_levels = tuple(float(level) for level in quantile_levels)
        if 0.5 not in self.quantile_levels:
            raise ValueError('quantile levels must include 0.5')
        self.median_index = self.quantile_levels.index(0.5)
        self.median_head = nn.Linear(in_features, 1)
        self.delta_head = nn.Linear(in_features, len(self.quantile_levels) - 1)

    def forward(self, features):
        params = self.median_head(features)
        increments = F.softplus(self.delta_head(features))
        lower_count = self.median_index
        upper_count = len(self.quantile_levels) - self.median_index - 1

        lower = increments[..., :lower_count]
        upper = increments[..., lower_count:lower_count + upper_count]
        if lower_count:
            lower = torch.flip(torch.cumsum(torch.flip(lower, dims=[-1]), dim=-1), dims=[-1])
        if upper_count:
            upper = torch.cumsum(upper, dim=-1)

        pieces = []
        if lower_count:
            pieces.append(params - lower)
        pieces.append(params)
        if upper_count:
            pieces.append(params + upper)
        return torch.cat(pieces, dim=-1)


class MSLLM(nn.Module):
    """Multi-scale load learning and multi-horizon prediction module."""

    def __init__(self, feature_dim=64, seq_len=96, pred_len=24,
                 quantile_levels=(0.05, 0.10, 0.50, 0.90, 0.95), dropout=0.3,
                 future_exog_dim=0):
        super().__init__()
        self.pred_len = int(pred_len)
        self.feature_dim = int(feature_dim)
        self.router = nn.Linear(feature_dim, feature_dim * 2)
        self.temporal_branch = TemporalLoadLearning(feature_dim, feature_dim, dropout=dropout / 2)
        self.spatial_branch = SpatialLoadLearning(feature_dim, feature_dim, dropout=dropout)
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.branch_weight = nn.Parameter(torch.zeros(1))
        self.horizon_queries = nn.Parameter(torch.randn(pred_len, feature_dim) * 0.02)
        self.future_exog_projection = (
            nn.Linear(future_exog_dim, feature_dim) if future_exog_dim else None
        )
        self.horizon_attention = nn.MultiheadAttention(
            embed_dim=feature_dim, num_heads=4, dropout=dropout, batch_first=True,
        )
        self.output_norm = nn.LayerNorm(feature_dim)
        self.quantile_head = MonotonicQuantileHead(feature_dim, quantile_levels)

    def forward(self, fused_features, future_exog=None, return_quantiles=False, branch_mode='both'):
        if branch_mode not in ('both', 'time_only', 'feature_only'):
            raise ValueError(f'unknown MSLLM branch mode: {branch_mode}')
        routed = self.router(fused_features)
        temporal_input, feature_input = torch.chunk(routed, 2, dim=-1)
        if branch_mode == 'time_only':
            fused = self.temporal_branch(temporal_input)
        elif branch_mode == 'feature_only':
            fused = self.spatial_branch(feature_input)
        else:
            temporal = self.temporal_branch(temporal_input)
            feature = self.spatial_branch(feature_input)
            weight = torch.sigmoid(self.branch_weight)
            fused = weight * temporal + (1.0 - weight) * feature
        fused = self.fusion(torch.cat([fused, fused_features], dim=-1))

        batch_size = fused.size(0)
        queries = self.horizon_queries.unsqueeze(0).expand(batch_size, -1, -1)
        if future_exog is not None and self.future_exog_projection is not None:
            queries = queries + self.future_exog_projection(future_exog.float())
        horizon_features, _ = self.horizon_attention(
            queries, fused, fused, need_weights=False,
        )
        horizon_features = self.output_norm(horizon_features + queries)
        quantiles = self.quantile_head(horizon_features)
        if return_quantiles:
            return quantiles
        median_index = self.quantile_head.median_index
        return quantiles[..., median_index:median_index + 1]
