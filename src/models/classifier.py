"""分类器头：MAGIC嵌入 → 2分类，供增量学习更新"""

import torch
import torch.nn as nn


class ClassifierHead(nn.Module):
    """轻量分类器：将MAGIC潜在嵌入映射到正常/攻击二分类

    架构: latent_dim(64) → 32 → 2
    由 IncrementalUpdater 在线更新权重
    """

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 32, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, latent_dim] → logits [batch, num_classes]"""
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回softmax概率"""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)
