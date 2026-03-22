"""增量学习模块：LwF + 数据回放，支持模型在线更新"""

import logging
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("cybershield.incremental")


class ReplayBuffer:
    """经验回放缓冲区：保存代表性样本用于防止灾难性遗忘"""

    def __init__(self, max_size: int = 1000):
        self.buffer = deque(maxlen=max_size)

    def add(self, features: np.ndarray, labels: np.ndarray):
        for x, y in zip(features, labels):
            self.buffer.append((x, y))

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        n = min(n, len(self.buffer))
        indices = np.random.choice(len(self.buffer), n, replace=False)
        items = [self.buffer[i] for i in indices]
        X = np.array([item[0] for item in items])
        y = np.array([item[1] for item in items])
        return X, y

    def __len__(self):
        return len(self.buffer)


class LwFLoss(nn.Module):
    """Learning without Forgetting 损失函数

    总损失 = 新任务损失 + alpha * 知识蒸馏损失
    """

    def __init__(self, alpha: float = 0.5, temperature: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature

    def forward(
        self,
        new_logits: torch.Tensor,
        targets: torch.Tensor,
        old_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 新任务损失
        task_loss = F.cross_entropy(new_logits, targets)

        if old_logits is None:
            return task_loss

        # 知识蒸馏损失
        old_probs = F.softmax(old_logits / self.temperature, dim=1)
        new_log_probs = F.log_softmax(new_logits / self.temperature, dim=1)
        distill_loss = F.kl_div(new_log_probs, old_probs, reduction="batchmean")
        distill_loss *= self.temperature ** 2

        return task_loss + self.alpha * distill_loss


class IncrementalUpdater:
    """增量学习更新器：将大模型分析结果转化为模型更新"""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.0001,
        lwf_alpha: float = 0.5,
        replay_size: int = 1000,
        device: str = "auto",
    ):
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = LwFLoss(alpha=lwf_alpha)
        self.replay_buffer = ReplayBuffer(replay_size)
        self.old_model_state = None
        self.update_count = 0

    def _save_old_model(self):
        """保存旧模型状态用于知识蒸馏"""
        self.old_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}

    def _get_old_logits(self, x: torch.Tensor) -> torch.Tensor | None:
        """用旧模型计算logits"""
        if self.old_model_state is None:
            return None
        old_state = self.model.state_dict()
        self.model.load_state_dict(self.old_model_state)
        self.model.eval()
        with torch.no_grad():
            old_logits = self.model(x)
        self.model.load_state_dict(old_state)
        return old_logits

    def update(
        self,
        new_features: np.ndarray,
        new_labels: np.ndarray,
        epochs: int = 5,
    ) -> dict:
        """执行增量更新

        Args:
            new_features: 大模型确认的新样本特征
            new_labels: 大模型给出的标签
            epochs: 更新轮次

        Returns:
            更新统计信息
        """
        self._save_old_model()
        self.model.train()

        # 混合新数据和回放数据
        if len(self.replay_buffer) > 0:
            replay_x, replay_y = self.replay_buffer.sample(min(len(new_features), len(self.replay_buffer)))
            all_x = np.concatenate([new_features, replay_x])
            all_y = np.concatenate([new_labels, replay_y])
        else:
            all_x, all_y = new_features, new_labels

        x_tensor = torch.tensor(all_x, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(all_y, dtype=torch.long).to(self.device)

        # 预计算旧模型logits（避免训练循环中inplace修改冲突）
        old_logits = self._get_old_logits(x_tensor)
        if old_logits is not None:
            old_logits = old_logits.detach()

        losses = []
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            logits = self.model(x_tensor)
            loss = self.loss_fn(logits, y_tensor, old_logits)
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())

        # 将新样本加入回放缓冲区
        self.replay_buffer.add(new_features, new_labels)
        self.update_count += 1

        stats = {
            "update_id": self.update_count,
            "new_samples": len(new_features),
            "replay_samples": len(all_x) - len(new_features),
            "final_loss": losses[-1],
            "loss_history": losses,
        }
        logger.info(
            f"Incremental update #{self.update_count}: "
            f"{len(new_features)} new + {stats['replay_samples']} replay, "
            f"loss={losses[-1]:.4f}"
        )
        return stats

    def convert_rules_to_samples(self, rules: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """将大模型生成的规则转换为训练样本

        规则格式: {"features": [...], "label": 0/1, "confidence": 0.0-1.0}
        """
        features = [r["features"] for r in rules if "features" in r]
        labels = [r["label"] for r in rules if "label" in r]
        if not features:
            return np.array([]), np.array([])
        return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)
