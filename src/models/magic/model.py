"""MAGIC: 掩码图自编码器异常检测模型 (USENIX Security 2024)"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool


class GraphEncoder(nn.Module):
    """GNN编码器：图数据 → 节点嵌入"""

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, num_layers: int = 3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(GATConv(in_dim, hidden_dim, heads=4, concat=False))
        self.norms.append(nn.LayerNorm(hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim, hidden_dim, heads=4, concat=False))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.convs.append(GATConv(hidden_dim, latent_dim, heads=4, concat=False))
        self.norms.append(nn.LayerNorm(latent_dim))

    def forward(self, x, edge_index):
        for conv, norm in zip(self.convs[:-1], self.norms[:-1]):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.elu(x)
        x = self.convs[-1](x, edge_index)
        x = self.norms[-1](x)
        return x


class GraphDecoder(nn.Module):
    """解码器：从潜在表示重建节点特征"""

    def __init__(self, latent_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class FeatureMasker:
    """特征掩码策略"""

    def __init__(self, mask_ratio: float = 0.4):
        self.mask_ratio = mask_ratio

    def mask(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """随机掩码节点特征，返回 (masked_x, mask_indices)"""
        n_nodes, n_feat = x.shape
        n_mask = int(n_nodes * self.mask_ratio)
        mask_idx = torch.randperm(n_nodes)[:n_mask]

        masked_x = x.clone()
        masked_x[mask_idx] = 0.0
        return masked_x, mask_idx


class MAGIC(nn.Module):
    """MAGIC: Masked Graph auto-encoder for Intrusion detection on Communication networks

    自监督预训练：掩码部分节点 → 编码 → 解码重建 → 重建误差作为异常分数
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        num_layers: int = 3,
        mask_ratio: float = 0.4,
    ):
        super().__init__()
        self.encoder = GraphEncoder(in_dim, hidden_dim, latent_dim, num_layers)
        self.decoder = GraphDecoder(latent_dim, hidden_dim, in_dim)
        self.masker = FeatureMasker(mask_ratio)
        self.in_dim = in_dim

    def forward(self, x, edge_index):
        """编码→解码，返回重建结果"""
        z = self.encoder(x, edge_index)
        x_recon = self.decoder(z)
        return x_recon, z

    def train_step(self, data) -> dict:
        """单步训练：掩码→编码→重建→计算损失"""
        x, edge_index = data.x, data.edge_index
        masked_x, mask_idx = self.masker.mask(x)

        z = self.encoder(masked_x, edge_index)
        x_recon = self.decoder(z)

        # 仅计算被掩码节点的重建损失
        loss = F.mse_loss(x_recon[mask_idx], x[mask_idx])
        return {"loss": loss, "recon": x_recon, "mask_idx": mask_idx}

    def anomaly_score(self, data) -> torch.Tensor:
        """计算每个节点的异常分数（重建误差）"""
        self.eval()
        with torch.no_grad():
            x, edge_index = data.x, data.edge_index
            z = self.encoder(x, edge_index)
            x_recon = self.decoder(z)
            scores = F.mse_loss(x_recon, x, reduction="none").mean(dim=1)
        return scores

    def get_embeddings(self, data) -> torch.Tensor:
        """获取节点嵌入（用于下游任务）"""
        self.eval()
        with torch.no_grad():
            return self.encoder(data.x, data.edge_index)
