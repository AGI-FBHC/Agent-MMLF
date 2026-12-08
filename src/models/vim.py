from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    """Remove right padding to keep temporal convolutions causal."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Residual causal temporal block."""

    def __init__(self, n_inputs, n_outputs, kernel_size, dilation=1, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.net = nn.Sequential(
            self.conv1, self.chomp1, nn.ReLU(), nn.Dropout(dropout),
            self.conv2, self.chomp2, nn.ReLU(), nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class ScaleTemporalEncoder(nn.Module):
    """Encode one temporal scale with a causal residual TCN."""

    def __init__(self, input_dim, out_channels, kernel_size=3, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            TemporalBlock(input_dim, out_channels, kernel_size, dilation=1, dropout=dropout),
            TemporalBlock(out_channels, out_channels, kernel_size, dilation=2, dropout=dropout),
        )

    def forward(self, x):
        return self.net(x)


class TemporalDynamicsView(nn.Module):
    """Multi-scale causal TCN with an FFT branch and semantic FiLM modulation.

    The input is the target history with shape ``[B, L, 1]``.  Native, daily and
    weekly branches are resampled to their own temporal resolution and projected
    back to the native length before gated fusion.
    """

    def __init__(self, input_dim=1, num_channels=None, kernel_size=3, dropout=0.3,
                 seq_len=96, steps_per_day=24, steps_per_week=168):
        super().__init__()
        out_channels = (num_channels or [32, 64, 64])[-1]
        self.seq_len = int(seq_len)
        self.out_dim = int(out_channels)
        unique_steps = []
        for step in (1, int(steps_per_day), int(steps_per_week)):
            step = max(1, min(int(step), self.seq_len))
            if step not in unique_steps:
                unique_steps.append(step)
        self.scale_steps = unique_steps
        self.scale_encoders = nn.ModuleList([
            ScaleTemporalEncoder(input_dim, out_channels, kernel_size, dropout)
            for _ in unique_steps
        ])

        fft_dim = seq_len // 2 + 1
        self.fft_projector = nn.Sequential(
            nn.Linear(fft_dim, out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        num_branches = len(unique_steps) + 1
        self.gate = nn.Linear(out_channels * num_branches, num_branches)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _resample_with_pool(x, step):
        """Average-pool a [B, C, L] tensor and restore its original length."""
        if step <= 1 or step >= x.size(-1):
            return x
        pooled = F.avg_pool1d(x, kernel_size=step, stride=step, ceil_mode=False)
        return F.interpolate(pooled, size=x.size(-1), mode='linear', align_corners=False)

    def forward(self, history_load, film=None):
        if history_load.ndim != 3 or history_load.size(-1) != 1:
            raise ValueError('history_load must have shape [B, L, 1]')
        x = history_load.transpose(1, 2)

        scale_features = []
        for step, encoder in zip(self.scale_steps, self.scale_encoders):
            scale_features.append(encoder(self._resample_with_pool(x, step)).transpose(1, 2))

        fft_complex = torch.fft.rfft(x, dim=-1)
        fft_amplitude = torch.abs(fft_complex).squeeze(1)
        fft_feature = self.fft_projector(fft_amplitude).unsqueeze(1)
        fft_feature = fft_feature.expand(-1, history_load.size(1), -1)
        scale_features.append(fft_feature)

        branch_stack = torch.stack(scale_features, dim=2)
        gate_input = branch_stack.reshape(branch_stack.size(0), branch_stack.size(1), -1)
        gate_weights = torch.softmax(self.gate(gate_input), dim=-1)
        temporal = (branch_stack * gate_weights.unsqueeze(-1)).sum(dim=2)
        temporal = self.dropout(temporal)

        if film is not None:
            gamma, beta = film
            temporal = gamma.unsqueeze(1) * temporal + beta.unsqueeze(1)
        return temporal


class ExogenousFactorsView(nn.Module):
    """Encode calendar and weather variables.

    ``onehot`` mode applies a shared linear projection to a multi-hot vector.
    ``embedding`` mode preserves compatibility with the legacy categorical
    calendar representation.
    """

    embedded_cardinalities = {
        4: (24, 7, 13, 2),
        5: (24, 7, 13, 2, 2),
    }

    def __init__(self, out_channels=64, exog_dim=4, mode='auto'):
        super().__init__()
        self.exog_dim = int(exog_dim)
        self.mode = mode
        self.onehot_projection = nn.Linear(self.exog_dim, out_channels)
        self.embedding_tables = None
        if mode in {'auto', 'embedding'} and self.exog_dim in self.embedded_cardinalities:
            cardinalities = self.embedded_cardinalities[self.exog_dim]
            embed_dim = max(2, out_channels // len(cardinalities))
            self.embedding_tables = nn.ModuleList([
                nn.Embedding(cardinality, embed_dim) for cardinality in cardinalities
            ])
            self.embedding_projection = nn.Linear(embed_dim * len(cardinalities), out_channels)
        else:
            self.embedding_projection = None

    def _use_onehot(self, exog_data):
        if self.mode == 'onehot':
            return True
        if self.mode == 'embedding':
            return False
        return self.exog_dim > 8 or exog_data.size(-1) > 8

    def forward(self, exog_data):
        if self._use_onehot(exog_data):
            return self.onehot_projection(exog_data.float())

        if self.embedding_tables is None:
            raise ValueError(f'no embedding schema for exog_dim={self.exog_dim}')
        categorical = exog_data.long()
        embedded = []
        for index, table in enumerate(self.embedding_tables):
            values = categorical[..., index]
            values = values.clamp(min=0, max=table.num_embeddings - 1)
            embedded.append(table(values))
        return self.embedding_projection(torch.cat(embedded, dim=-1))


class GCNLayer(nn.Module):
    """Dense graph convolution over the node dimension."""

    def __init__(self, in_features, out_features, dropout=0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adjacency):
        support = torch.matmul(x, self.weight)
        if adjacency.ndim == 2:
            output = torch.einsum('nm,bmc->bnc', adjacency, support)
        elif adjacency.ndim == 3:
            output = torch.bmm(adjacency, support)
        else:
            raise ValueError('adjacency must have shape [N, N] or [B, N, N]')
        return self.dropout(F.relu(output))


class SpatialAggregationView(nn.Module):
    """Mixed-graph spatial encoder with target-aware readout.

    Node histories are compressed into behavior summaries, propagated through
    the supplied graph, and read at either the target node or a learned
    attention query for aggregate targets.
    """

    def __init__(self, in_channels=1, out_channels=64, num_layers=2, dropout=0.2,
                 num_nodes=None, learnable_rank=8, learnable_weight=0.1):
        super().__init__()
        self.learnable_embeddings = None
        self.learnable_weight = float(learnable_weight)
        if num_nodes:
            self.learnable_embeddings = nn.Parameter(torch.randn(int(num_nodes), int(learnable_rank)) * 0.02)
        self.node_encoder = nn.Sequential(
            nn.Linear(5, out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels, out_channels),
        )
        self.layers = nn.ModuleList([
            GCNLayer(out_channels, out_channels, dropout) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(out_channels) for _ in range(num_layers)])
        self.aggregate_query = nn.Parameter(torch.randn(out_channels) * 0.02)

    @staticmethod
    def _normalize_adjacency(adjacency):
        if adjacency is None:
            return None
        adjacency = adjacency.float()
        node_count = adjacency.size(-1)
        eye = torch.eye(node_count, device=adjacency.device, dtype=adjacency.dtype)
        if adjacency.ndim == 2:
            adjacency = adjacency + eye
            degree = adjacency.sum(dim=-1).clamp_min(1e-6)
            inv_sqrt = degree.rsqrt()
            return inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
        adjacency = adjacency + eye.unsqueeze(0)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return adjacency / degree

    @staticmethod
    def _node_summaries(spatial):
        if spatial.ndim == 4:
            if spatial.size(-1) != 1:
                raise ValueError('spatial must have shape [B, N, L, 1]')
            spatial = spatial.squeeze(-1)
        if spatial.ndim != 3:
            raise ValueError('spatial must have shape [B, N, L]')
        mean = spatial.mean(dim=-1)
        std = spatial.std(dim=-1, unbiased=False)
        last = spatial[..., -1]
        first = spatial[..., 0]
        diff = spatial.diff(dim=-1)
        mean_abs_diff = diff.abs().mean(dim=-1) if diff.size(-1) else torch.zeros_like(mean)
        dynamic_range = last - first
        return torch.stack([mean, std, last, mean_abs_diff, dynamic_range], dim=-1)

    def forward(self, spatial, adjacency=None, target_node=None):
        node_count = spatial.size(1)
        node_x = self.node_encoder(self._node_summaries(spatial))
        normalized_adj = self._normalize_adjacency(adjacency)
        if normalized_adj is None:
            normalized_adj = torch.eye(node_count, device=node_x.device, dtype=node_x.dtype)
        if self.learnable_embeddings is not None and self.learnable_embeddings.size(0) == node_count:
            learnable = torch.tanh(self.learnable_embeddings @ self.learnable_embeddings.T)
            learnable = learnable - torch.diag_embed(torch.diagonal(learnable))
            normalized_adj = self._normalize_adjacency(normalized_adj + self.learnable_weight * learnable)

        for layer, norm in zip(self.layers, self.norms):
            node_x = norm(node_x + layer(node_x, normalized_adj))

        if target_node is None:
            scores = torch.matmul(node_x, self.aggregate_query) / math.sqrt(node_x.size(-1))
            weights = torch.softmax(scores, dim=1)
            context = (node_x * weights.unsqueeze(-1)).sum(dim=1)
        else:
            index = target_node
            if not torch.is_tensor(index):
                index = torch.full((node_x.size(0),), int(index), device=node_x.device)
            index = index.to(node_x.device).long().view(-1)
            context = node_x[torch.arange(node_x.size(0), device=node_x.device), index]
        return context.unsqueeze(1).expand(-1, spatial.size(2), -1)


class SemanticUncertaintyView(nn.Module):
    """Per-node semantic encoder with quality-aware FiLM generation."""

    def __init__(self, bert_dim=768, out_channels=64, seq_len=96, dropout=0.3,
                 quality_cardinality=4, behavior_dim=64):
        super().__init__()
        self.behavior_projection = nn.Sequential(
            nn.Linear(behavior_dim, out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels, out_channels),
        )
        self.semantic_projection = nn.Sequential(
            nn.Linear(bert_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, out_channels),
        )
        self.quality_embedding = nn.Embedding(quality_cardinality, out_channels)
        self.film_generator = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels * 2),
        )
        self.seq_len = int(seq_len)
        self.out_dim = int(out_channels)

    def forward(self, semantic_data, semantic_quality=None, target_node=None, num_nodes=None,
                behavior=None):
        if semantic_data.ndim == 2:
            semantic_data = semantic_data.unsqueeze(0)
        if semantic_data.ndim != 3:
            raise ValueError('semantic_data must have shape [N, D] or [B, N, D]')

        batch_size = semantic_data.size(0)
        if semantic_data.size(1) == 1 and num_nodes and num_nodes > 1:
            semantic_data = semantic_data.expand(batch_size, num_nodes, semantic_data.size(-1))

        node_semantic = self.semantic_projection(semantic_data.float())
        if semantic_quality is None:
            quality = torch.zeros(node_semantic.shape[:2], dtype=torch.long, device=node_semantic.device)
        else:
            quality = semantic_quality.to(node_semantic.device).long()
            if quality.ndim == 1:
                quality = quality.unsqueeze(0).expand(batch_size, -1)
            quality = quality.clamp(min=0, max=self.quality_embedding.num_embeddings - 1)
        node_semantic = node_semantic + self.quality_embedding(quality)

        if target_node is None:
            target_semantic = node_semantic.mean(dim=1)
        else:
            index = target_node
            if not torch.is_tensor(index):
                index = torch.full((batch_size,), int(index), device=node_semantic.device)
            index = index.to(node_semantic.device).long().view(-1)
            target_semantic = node_semantic[
                torch.arange(batch_size, device=node_semantic.device), index
            ]

        film_params = self.film_generator(target_semantic)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        gamma = 1.0 + torch.tanh(gamma)
        semantic_sequence = target_semantic.unsqueeze(1).expand(-1, self.seq_len, -1)
        behavior_embedding = None
        if behavior is not None:
            behavior_embedding = self.behavior_projection(behavior.float())
        return semantic_sequence, (gamma, beta), node_semantic, behavior_embedding
