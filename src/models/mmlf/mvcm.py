import torch
import torch.nn as nn
import torch.nn.functional as F

class SRNet(nn.Module):
    """
    共享回归网络 (Shared Regression Network)
    用于提取所有视角之间的共享特征
    """
    def __init__(self, in_channels_total, out_channels):
        super(SRNet, self).__init__()
        # 通过多层感知机 (MLP) 融合并压缩特征
        self.net = nn.Sequential(
            nn.Linear(in_channels_total, out_channels * 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(out_channels * 2, out_channels)
        )

    def forward(self, views_list):
        # 将四个视角的特征在最后一个维度拼接 [batch_size, seq_len, 4 * channels]
        concatenated = torch.cat(views_list, dim=-1)
        # 提取出共享的 Shared View: [batch_size, seq_len, channels]
        return self.net(concatenated)

class DFNet(nn.Module):
    """
    视角特异性特征提取网络 (Deep Feature Network)
    用于提取单个视角的深层次隐藏模式
    """
    def __init__(self, channels):
        super(DFNet, self).__init__()
        # 保持维度不变的深层特征变换
        self.net = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(channels, channels)
        )

    def forward(self, x):
        return self.net(x)

class CrossViewTemporalAttention(nn.Module):
    """
    跨视角时序注意力机制 (Cross-view Temporal Attention)
    """
    def __init__(self, embed_dim):
        super(CrossViewTemporalAttention, self).__init__()
        # 定义 Q, K, V 的线性映射
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # 缩放因子 (根号下 embed_dim)
        self.scale = embed_dim ** -0.5
        
        # 最终的输出映射和归一化
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, shared_view, specific_views):
        """
        shared_view: [batch_size, seq_len, embed_dim]
        specific_views: 4 个 tensor 组成的 list，每个 tensor 为 [batch_size, seq_len, embed_dim]
        """
        B, L, C = shared_view.size()
        
        # 将 4 个特异视角堆叠起来，作为 K 和 V 的候选集
        # 堆叠后形状: [batch_size, seq_len, 4, embed_dim]
        V_stack = torch.stack(specific_views, dim=2) 
        
        # 为了在每个时间步 (seq_len) 上独立计算 4 个视角的注意力权重，我们将 B 和 L 维度合并
        # Q 来源于 shared_view -> 形状: [B*L, 1, C]
        Q = self.q_proj(shared_view).view(B * L, 1, C)
        
        # K, V 来源于 specific_views -> 形状: [B*L, 4, C]
        K = self.k_proj(V_stack).view(B * L, 4, C)
        V = self.v_proj(V_stack).view(B * L, 4, C)
        
        # 计算注意力分数: Q * K^T
        # 结果形状: [B*L, 1, 4] (代表在每个时间步上，对 4 个视角的关注度)
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # 计算上下文向量: attn_weights * V
        # 结果形状: [B*L, 1, C]
        context = torch.bmm(attn_weights, V)
        
        # 恢复回原来的维度: [batch_size, seq_len, C]
        context = context.view(B, L, C)
        
        # 残差连接 (将融合特征与 Shared View 相加) 并进行 LayerNorm
        fused_out = self.layer_norm(shared_view + self.out_proj(context))
        
        return fused_out

class MVCM(nn.Module):
    """
    多视角协同模块主类 (整合 SRNet, DFNet 和 Attention)
    """
    def __init__(self, feature_dim=64, num_views=4):
        super(MVCM, self).__init__()
        # 初始化提取 Shared View 的网络
        self.srnet = SRNet(in_channels_total=feature_dim * num_views, out_channels=feature_dim)
        
        # 初始化 4 个独立的 DFNet (使用 ModuleList 容纳)
        self.dfnets = nn.ModuleList([DFNet(feature_dim) for _ in range(num_views)])
        
        # 初始化注意力层
        self.attention = CrossViewTemporalAttention(embed_dim=feature_dim)

    def forward(self, views_list):
        """
        接收 VIM 传来的 4 个视角的特征列表
        """
        # 1. 提取共享特征
        shared_view = self.srnet(views_list)
        
        # 2. 独立提取特异特征
        specific_views = [dfnet(view) for dfnet, view in zip(self.dfnets, views_list)]
        
        # 3. 跨视角融合
        fused_features = self.attention(shared_view, specific_views)
        
        return fused_features