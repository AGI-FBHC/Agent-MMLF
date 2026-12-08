from __future__ import annotations

import torch
import torch.nn as nn

from .msllm import MSLLM
from .mvcm import MVCM
from .vim import (
    ExogenousFactorsView,
    SemanticUncertaintyView,
    SpatialAggregationView,
    TemporalDynamicsView,
)


class MMLF(nn.Module):
    """Multi-Scale Multi-View Collaborative Modeling Framework.

    The model keeps the paper-level pipeline ``four views -> MVCM -> MSLLM``.
    New batch fields are backward compatible, so the previous point-forecast
    training path only needs ``history``, ``exog`` and ``spatial``.
    """

    def __init__(
        self,
        seq_len=96,
        pred_len=24,
        feature_dim=64,
        exog_dim=4,
        exog_mode='auto',
        steps_per_day=24,
        steps_per_week=168,
        quantile_levels=(0.05, 0.10, 0.50, 0.90, 0.95),
        semantic_dim=768,
        behavior_dim=64,
        num_nodes=None,
        graph_learnable_rank=8,
        future_exog_dim=0,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.feature_dim = int(feature_dim)

        self.temporal_view = TemporalDynamicsView(
            seq_len=seq_len,
            num_channels=[32, feature_dim, feature_dim],
            steps_per_day=steps_per_day,
            steps_per_week=steps_per_week,
        )
        self.exog_view = ExogenousFactorsView(
            out_channels=feature_dim,
            exog_dim=exog_dim,
            mode=exog_mode,
        )
        self.spatial_view = SpatialAggregationView(
            in_channels=1,
            out_channels=feature_dim,
            num_nodes=num_nodes,
            learnable_rank=graph_learnable_rank,
        )
        self.semantic_view = SemanticUncertaintyView(
            bert_dim=semantic_dim,
            out_channels=feature_dim,
            seq_len=seq_len,
            behavior_dim=behavior_dim,
        )
        self.missing_semantic = nn.Parameter(torch.randn(1, 1, semantic_dim) * 0.02)
        self.mvcm = MVCM(feature_dim=feature_dim, num_views=4)
        self.msllm = MSLLM(
            feature_dim=feature_dim,
            seq_len=seq_len,
            pred_len=pred_len,
            quantile_levels=quantile_levels,
            future_exog_dim=future_exog_dim,
        )

    def forward(self, batch_data, return_quantiles=False, return_aux=False):
        history = batch_data['history']
        exog = batch_data['exog']
        spatial = batch_data['spatial']
        batch_size, node_count = spatial.shape[:2]

        semantic = batch_data.get('semantic')
        if semantic is None:
            semantic = self.missing_semantic.expand(batch_size, node_count, -1)

        semantic_quality = batch_data.get('semantic_quality')
        if semantic_quality is None:
            semantic_quality = torch.full(
                (node_count,), 3, dtype=torch.long, device=spatial.device,
            )

        target_node = batch_data.get('target_node')
        if torch.is_tensor(target_node) and target_node.numel() and bool((target_node < 0).all()):
            target_node = None
        adjacency = batch_data.get('adjacency')

        semantic_sequence, film, semantic_nodes, behavior_nodes = self.semantic_view(
            semantic,
            semantic_quality=semantic_quality,
            target_node=target_node,
            num_nodes=node_count,
            behavior=batch_data.get('behavior'),
        )
        temporal = self.temporal_view(history, film=film)
        exogenous = self.exog_view(exog)
        spatial_feature = self.spatial_view(
            spatial,
            adjacency=adjacency,
            target_node=target_node,
        )
        fused = self.mvcm([temporal, exogenous, spatial_feature, semantic_sequence])
        outputs = self.msllm(
            fused,
            future_exog=batch_data.get('future_exog'),
            return_quantiles=return_quantiles,
        )
        if not return_aux:
            return outputs
        aux = {
            'semantic_nodes': semantic_nodes,
            'behavior_nodes': behavior_nodes,
            'target_node': target_node,
        }
        return outputs, aux
