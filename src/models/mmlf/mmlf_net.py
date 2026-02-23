import torch
import torch.nn as nn

# 导入我们刚刚写好的三大核心组件
from .vim import TemporalDynamicsView, ExogenousFactorsView, SpatialAggregationView, SemanticUncertaintyView
from .mvcm import MVCM
from .msllm import MSLLM

class MMLF(nn.Module):
    """
    MMLF: Multi-Scale Multi-View Collaborative Modeling Framework
    用于短期负载预测的完整端到端模型
    """
    def __init__(self, seq_len=96, pred_len=24, feature_dim=64, exog_dim=4):
        super(MMLF, self).__init__()
        
        # 1. View Initialization Module (VIM)
        self.temporal_view = TemporalDynamicsView(seq_len=seq_len, num_channels=[32, feature_dim, feature_dim])
        self.exog_view = ExogenousFactorsView(out_channels=feature_dim, exog_dim=exog_dim)
        self.spatial_view = SpatialAggregationView(out_channels=feature_dim)
        self.semantic_view = SemanticUncertaintyView(out_channels=feature_dim, seq_len=seq_len)
        
        # 2. Multi-View Collaborative Module (MVCM)
        self.mvcm = MVCM(feature_dim=feature_dim, num_views=4)
        
        # 3. Multi-Scale Load Learning Module (MSLLM)
        self.msllm = MSLLM(feature_dim=feature_dim, seq_len=seq_len, pred_len=pred_len)

    def forward(self, batch_data):
        """
        batch_data: DataLoader 吐出的字典
        """
        # 1. 提取各个视角的数据
        history = batch_data['history']   # [B, L, 1]
        exog = batch_data['exog']         # [B, L, 4]
        spatial = batch_data['spatial']   # [B, N, L, 1]
        semantic = batch_data['semantic'] # [B, 1, 768]
        
        # 2. 视角初始化 (VIM)
        v1 = self.temporal_view(history)
        v2 = self.exog_view(exog)
        v3 = self.spatial_view(spatial)
        v4 = self.semantic_view(semantic)
        
        # 3. 多视角协同融合 (MVCM)
        fused_features = self.mvcm([v1, v2, v3, v4])
        
        # 4. 多尺度学习与预测输出 (MSLLM)
        predictions = self.msllm(fused_features)
        
        return predictions