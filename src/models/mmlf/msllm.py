import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalLoadLearning(nn.Module):
    """
    时间多尺度学习分支 (对应 Hour/Day/Week/Month)
    使用不同扩张率 (Dilation) 的 1D 卷积来捕捉不同时间分辨率的模式
    """
    def __init__(self, in_channels, out_channels):
        super(TemporalLoadLearning, self).__init__()
        # Hour level (短期局部特征)
        self.conv_hour = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        # Day level (中期周期特征，使用更大的扩张率)
        self.conv_day = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=2, dilation=2)
        # Week/Month level (长期趋势特征)
        self.conv_week = nn.Conv1d(in_channels, out_channels - 2*(out_channels // 3), kernel_size=3, padding=4, dilation=4)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        # x shape: [batch_size, seq_len, channels]
        x_t = x.transpose(1, 2) # 转换为 [B, C, L] 适配 Conv1d
        
        out_hour = self.relu(self.conv_hour(x_t))
        out_day = self.relu(self.conv_day(x_t))
        out_week = self.relu(self.conv_week(x_t))
        
        # 拼接多尺度时间特征
        out = torch.cat([out_hour, out_day, out_week], dim=1) # [B, out_channels, L]
        return out.transpose(1, 2) # 转换回 [B, L, C]

class SpatialLoadLearning(nn.Module):
    """
    空间多尺度学习分支 (对应 Customer/Building/Region)
    通过全连接层映射空间层级的抽象特征
    """
    def __init__(self, in_channels, out_channels):
        super(SpatialLoadLearning, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(out_channels, out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        # x shape: [batch_size, seq_len, channels]
        return self.net(x)

class MSLLM(nn.Module):
    """
    多尺度负载学习模块主类 (包含 Router 和 Fusion)
    """
    def __init__(self, feature_dim=64, seq_len=96, pred_len=24):
        super(MSLLM, self).__init__()
        # 1. Multi-scale Router (特征分发路由)
        self.router_spatial = nn.Linear(feature_dim, feature_dim)
        self.router_temporal = nn.Linear(feature_dim, feature_dim)
        
        # 2. 两个平行的学习分支
        self.spatial_branch = SpatialLoadLearning(in_channels=feature_dim, out_channels=feature_dim)
        self.temporal_branch = TemporalLoadLearning(in_channels=feature_dim, out_channels=feature_dim)
        
        # 3. Multi-Scale Forecasting Fusion (多尺度融合与最终预测输出)
        # 将空间和时间特征拼接，维度翻倍
        fused_dim = feature_dim * 2
        
        # 将序列特征展平，映射到预测目标长度
        # Flatten 后的维度 = fused_dim * seq_len
        self.flatten_dim = fused_dim * seq_len
        
        self.fusion_and_forecast = nn.Sequential(
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, pred_len)
        )

    def forward(self, fused_features):
        """
        fused_features: [batch_size, seq_len, feature_dim] (来自 MVCM 的输出)
        """
        # 1. 路由分发
        routed_s = self.router_spatial(fused_features)
        routed_t = self.router_temporal(fused_features)
        
        # 2. 多尺度学习
        spatial_out = self.spatial_branch(routed_s)     # [B, L, C]
        temporal_out = self.temporal_branch(routed_t)   # [B, L, C]
        
        # 3. 融合
        # 沿着特征维度拼接: [batch_size, seq_len, feature_dim * 2]
        multi_scale_fused = torch.cat([spatial_out, temporal_out], dim=-1)
        
        # 展平以便全连接层进行最终的时间序列输出
        batch_size = multi_scale_fused.size(0)
        flattened = multi_scale_fused.view(batch_size, -1) # [batch_size, flatten_dim]
        
        # 4. 预测输出
        predictions = self.fusion_and_forecast(flattened)  # [batch_size, pred_len]
        
        # 增加一个特征维度以对齐目标值格式 [batch_size, pred_len, 1]
        return predictions.unsqueeze(-1)