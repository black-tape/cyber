"""DeepStage决策Agent：GNN+LSTM+PPO多模态感知与决策"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool

logger = logging.getLogger("cybershield.agent")


# ============ 感知层 ============

class GNNPerception(nn.Module):
    """GNN感知模块：识别图上的横向移动模式"""

    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=4, concat=False)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=4, concat=False)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, batch=None):
        h = F.elu(self.norm1(self.conv1(x, edge_index)))
        h = F.elu(self.norm2(self.conv2(h, edge_index)))
        if batch is not None:
            h = global_mean_pool(h, batch)
        return h


class LSTMPerception(nn.Module):
    """LSTM感知模块：捕获攻击时序节奏"""

    def __init__(self, in_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x_seq):
        """x_seq: [batch, seq_len, features]"""
        output, (h_n, _) = self.lstm(x_seq)
        return self.norm(h_n[-1])


class AutoEncoderPerception(nn.Module):
    """AutoEncoder感知模块：检测稀疏异常"""

    def __init__(self, in_dim: int, latent_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ELU(),
            nn.Linear(64, latent_dim), nn.ELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ELU(),
            nn.Linear(64, in_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon

    def anomaly_score(self, x):
        _, recon = self.forward(x)
        return F.mse_loss(recon, x, reduction="none").mean(dim=1)


class PerceptionFusion(nn.Module):
    """多模态感知融合：GNN + LSTM + AE → 统一威胁嵌入"""

    def __init__(self, gnn_dim: int, lstm_dim: int, ae_dim: int, out_dim: int = 128):
        super().__init__()
        total = gnn_dim + lstm_dim + ae_dim
        self.attention = nn.Sequential(
            nn.Linear(total, total),
            nn.Tanh(),
            nn.Linear(total, 3),
            nn.Softmax(dim=-1),
        )
        self.project = nn.Sequential(
            nn.Linear(total, out_dim),
            nn.ELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, gnn_out, lstm_out, ae_out):
        concat = torch.cat([gnn_out, lstm_out, ae_out], dim=-1)
        weights = self.attention(concat)  # [batch, 3]
        # 加权融合
        parts = [gnn_out, lstm_out, ae_out]
        dims = [p.shape[-1] for p in parts]
        weighted = torch.cat([
            parts[i] * weights[:, i:i+1] for i in range(3)
        ], dim=-1)
        return self.project(weighted)


# ============ 决策层 ============

class PPOPolicy(nn.Module):
    """PPO策略网络：Actor-Critic"""

    def __init__(self, state_dim: int, n_actions: int = 3):
        super().__init__()
        # Actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
            nn.Linear(64, n_actions),
        )
        # Critic
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
            nn.Linear(64, 1),
        )

    def forward(self, state):
        logits = self.actor(state)
        value = self.critic(state)
        return logits, value

    def get_action(self, state):
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action, dist.log_prob(action), value.squeeze(-1)


class ThresholdDecision:
    """基于置信度的阈值决策（PPO的简化替代/补充）"""

    def __init__(self, block_threshold: float = 0.9, mark_threshold: float = 0.5):
        self.block_threshold = block_threshold
        self.mark_threshold = mark_threshold

    def decide(self, anomaly_scores: torch.Tensor) -> torch.Tensor:
        """0=放行, 1=标记, 2=阻断"""
        decisions = torch.zeros_like(anomaly_scores, dtype=torch.long)
        decisions[anomaly_scores >= self.block_threshold] = 2
        decisions[
            (anomaly_scores >= self.mark_threshold) &
            (anomaly_scores < self.block_threshold)
        ] = 1
        return decisions


# ============ 完整Agent ============

class DeepStageAgent(nn.Module):
    """DeepStage: 完整的多模态感知+决策Agent"""

    def __init__(
        self,
        node_feat_dim: int = 16,
        flow_feat_dim: int = 50,
        gnn_hidden: int = 128,
        lstm_hidden: int = 64,
        ae_latent: int = 32,
        fusion_dim: int = 128,
    ):
        super().__init__()
        self.gnn = GNNPerception(node_feat_dim, gnn_hidden)
        self.lstm = LSTMPerception(flow_feat_dim, lstm_hidden)
        self.ae = AutoEncoderPerception(flow_feat_dim, ae_latent)
        self.fusion = PerceptionFusion(gnn_hidden, lstm_hidden, ae_latent, fusion_dim)
        self.policy = PPOPolicy(fusion_dim, n_actions=3)
        self.threshold = ThresholdDecision()

    def perceive(self, graph_data, flow_sequence, flow_features):
        """感知层：多模态特征提取"""
        gnn_out = self.gnn(graph_data.x, graph_data.edge_index)
        if gnn_out.dim() == 2 and gnn_out.shape[0] > 1:
            gnn_out = gnn_out.mean(dim=0, keepdim=True)

        lstm_out = self.lstm(flow_sequence)
        ae_latent, _ = self.ae(flow_features)

        # 对齐batch维度
        batch_size = flow_features.shape[0]
        if gnn_out.shape[0] != batch_size:
            gnn_out = gnn_out.expand(batch_size, -1)

        return self.fusion(gnn_out, lstm_out, ae_latent)

    def decide(self, state):
        """决策层：基于感知结果做出动作"""
        action, log_prob, value = self.policy.get_action(state)
        return {"action": action, "log_prob": log_prob, "value": value}

    def forward(self, graph_data, flow_sequence, flow_features):
        state = self.perceive(graph_data, flow_sequence, flow_features)
        return self.decide(state)
