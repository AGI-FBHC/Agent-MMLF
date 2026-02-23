import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. Temporal Dynamics View (时间动态视角)
# ==========================================
class Chomp1d(nn.Module):
    """
    裁剪模块：用于保证 TCN 的因果性（Causal Convolution）。
    在 1D 卷积后，裁剪掉右侧多填充出来的时间步，确保当前时间步只能看到过去的数据，不能看到未来。
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    """TCN 的基础残差块"""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalDynamicsView(nn.Module):
    """时间动态视角提取模块 (TCN + FFT)"""
    def __init__(self, input_dim=1, num_channels=[32, 64, 64], kernel_size=3, dropout=0.3, seq_len=96):
        super(TemporalDynamicsView, self).__init__()
        
        # --- TCN 分支 ---
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            layers.append(TemporalBlock(in_channels, out_channels, kernel_size, stride=1, 
                                        dilation=dilation_size, padding=padding, dropout=dropout))
        self.tcn = nn.Sequential(*layers)
        
        # --- FFT 分支 ---
        fft_out_dim = seq_len // 2 + 1
        self.fft_projector = nn.Sequential(
            nn.Linear(fft_out_dim, num_channels[-1]),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # --- 融合层 ---
        self.out_dim = num_channels[-1]
        self.fusion = nn.Sequential(
            nn.Linear(self.out_dim * 2, self.out_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, history_load):
        # FFT 特征
        history_transposed = history_load.transpose(1, 2)
        fft_complex = torch.fft.rfft(history_transposed, dim=-1) 
        fft_amplitude = torch.abs(fft_complex)
        fft_features = self.fft_projector(fft_amplitude.squeeze(1))
        fft_features = fft_features.unsqueeze(1).repeat(1, history_load.size(1), 1)

        # TCN 特征
        tcn_out = self.tcn(history_transposed)
        tcn_features = tcn_out.transpose(1, 2)
        
        # 特征融合
        concat_features = torch.cat([tcn_features, fft_features], dim=-1)
        return self.fusion(concat_features)

# ==========================================
# 2. Exogenous Factors View (外生因素视角)
# ==========================================
class ExogenousFactorsView(nn.Module):
    """外生因素视角提取模块 (连续变量映射 + 离散变量 Embedding)"""
    def __init__(self, out_channels=64, exog_dim=4):
        super(ExogenousFactorsView, self).__init__()
        self.exog_dim = exog_dim
        self.hour_emb = nn.Embedding(num_embeddings=24, embedding_dim=16)
        self.dow_emb = nn.Embedding(num_embeddings=7, embedding_dim=8)
        self.hol_emb = nn.Embedding(num_embeddings=2, embedding_dim=4)
        
        if exog_dim == 4:
            self.temp_proj = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(),
                nn.Dropout(0.2)
            )
            concat_dim = 16 + 8 + 4 + 16
        else:
            self.month_emb = nn.Embedding(num_embeddings=13, embedding_dim=8)
            self.weekend_emb = nn.Embedding(num_embeddings=2, embedding_dim=4)
            concat_dim = 16 + 8 + 8 + 4 + 4
        
        self.fusion = nn.Sequential(
            nn.Linear(concat_dim, out_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(out_channels, out_channels)
        )

    def forward(self, exog_data):
        if self.exog_dim == 4:
            temp = exog_data[:, :, 0:1]
            hour = exog_data[:, :, 1].long()
            dow = exog_data[:, :, 2].long()
            hol = exog_data[:, :, 3].long()
            
            hour_feat = self.hour_emb(hour)
            dow_feat = self.dow_emb(dow)
            hol_feat = self.hol_emb(hol)
            temp_feat = self.temp_proj(temp)
            
            concat_feat = torch.cat([temp_feat, hour_feat, dow_feat, hol_feat], dim=-1)
        else:
            hour = exog_data[:, :, 0].long()
            dow = exog_data[:, :, 1].long()
            month = exog_data[:, :, 2].long()
            weekend = exog_data[:, :, 3].long()
            hol = exog_data[:, :, 4].long()
            
            hour_feat = self.hour_emb(hour)
            dow_feat = self.dow_emb(dow)
            month_feat = self.month_emb(month)
            weekend_feat = self.weekend_emb(weekend)
            hol_feat = self.hol_emb(hol)
            
            concat_feat = torch.cat([hour_feat, dow_feat, month_feat, weekend_feat, hol_feat], dim=-1)
        
        return self.fusion(concat_feat)

# ==========================================
# 3. Spatial Aggregation View (空间聚合视角)
# ==========================================
class GCNLayer(nn.Module):
    """基础图卷积层"""
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        support = torch.matmul(x, self.weight) 
        output = torch.einsum('vw, bwlc -> bvlc', adj, support)
        return output

class SpatialAggregationView(nn.Module):
    """空间聚合视角提取模块 (包含 GCN)"""
    def __init__(self, in_channels=1, out_channels=64):
        super(SpatialAggregationView, self).__init__()
        self.gcn = GCNLayer(in_features=in_channels, out_features=out_channels)
        self.activation = nn.ReLU()

    def forward(self, spatial_data, adj_matrix=None):
        batch_size, num_nodes, seq_len, _ = spatial_data.size()
        
        # 容错：若无邻接矩阵传入，默认生成单位矩阵（即自身到自身的连接）
        if adj_matrix is None:
            adj_matrix = torch.eye(num_nodes).to(spatial_data.device)
            
        gcn_out = self.activation(self.gcn(spatial_data, adj_matrix)) 
        # 聚合节点特征表示整体空间协同
        spatial_features = torch.mean(gcn_out, dim=1) 
        return spatial_features

# ==========================================
# 4. Semantic Uncertainty View (语义不确定性视角)
# ==========================================
class SemanticUncertaintyView(nn.Module):
    """语义不确定性视角提取模块 (BERT特征映射)"""
    def __init__(self, bert_dim=768, out_channels=64, seq_len=96):
        super(SemanticUncertaintyView, self).__init__()
        self.semantic_proj = nn.Sequential(
            nn.Linear(bert_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, out_channels)
        )
        self.seq_len = seq_len

    def forward(self, semantic_data):
        x = semantic_data.squeeze(1)
        semantic_features = self.semantic_proj(x)
        # 将静态的全局语义特征广播到每个时间步
        semantic_features = semantic_features.unsqueeze(1).repeat(1, self.seq_len, 1)
        return semantic_features