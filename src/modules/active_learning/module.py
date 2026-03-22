"""SDA2E主动学习模块：相似性引导的样本选择策略"""

import logging

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("cybershield.active_learning")


class ConfidenceEstimator:
    """基于异常分数的置信度评估"""

    def __init__(self, high: float = 0.9, low: float = 0.5):
        self.high = high
        self.low = low
        self._threshold = None

    def fit(self, normal_scores: np.ndarray):
        """从正常样本的异常分数学习阈值"""
        self._threshold = np.percentile(normal_scores, 95)

    def estimate(self, anomaly_scores: np.ndarray) -> np.ndarray:
        """将异常分数转换为置信度 (0-1, 1=确信正常)"""
        if self._threshold is None:
            self._threshold = np.median(anomaly_scores)
        # Sigmoid归一化
        confidence = 1.0 / (1.0 + np.exp(anomaly_scores - self._threshold))
        return confidence

    def categorize(self, confidence: np.ndarray) -> np.ndarray:
        """分类决策：0=放行, 1=标记, 2=阻断"""
        decisions = np.zeros_like(confidence, dtype=np.int64)
        decisions[confidence < self.low] = 2   # 低置信 → 阻断
        decisions[(confidence >= self.low) & (confidence < self.high)] = 1  # 中 → 标记
        return decisions


class DiversitySampler:
    """多样性采样：避免选择冗余样本"""

    def __init__(self, diversity_weight: float = 0.3):
        self.diversity_weight = diversity_weight

    def select(
        self,
        embeddings: np.ndarray,
        uncertainty: np.ndarray,
        budget: int,
    ) -> np.ndarray:
        """综合不确定性和多样性选择样本"""
        n = len(embeddings)
        budget = min(budget, n)

        # 归一化不确定性分数
        u_norm = (uncertainty - uncertainty.min()) / (uncertainty.max() - uncertainty.min() + 1e-8)

        selected = []
        available = set(range(n))

        # 贪心选择：每轮选不确定性*多样性最高的
        for _ in range(budget):
            if not available:
                break

            candidates = np.array(list(available))
            scores = u_norm[candidates]

            if selected:
                # 计算与已选样本的最小距离（多样性）
                sel_emb = embeddings[selected]
                cand_emb = embeddings[candidates]
                sim = cosine_similarity(cand_emb, sel_emb).max(axis=1)
                diversity = 1.0 - sim
                scores = (1 - self.diversity_weight) * scores + self.diversity_weight * diversity

            best = candidates[np.argmax(scores)]
            selected.append(best)
            available.discard(best)

        return np.array(selected)


class ActiveLearningModule:
    """SDA2E主动学习：当小Agent不确定时，选择最有价值的样本查询大模型"""

    def __init__(
        self,
        confidence_high: float = 0.9,
        confidence_low: float = 0.5,
        query_budget: float = 0.05,
        diversity_weight: float = 0.3,
    ):
        self.confidence = ConfidenceEstimator(confidence_high, confidence_low)
        self.sampler = DiversitySampler(diversity_weight)
        self.query_budget = query_budget
        self.query_history = []

    def fit_threshold(self, normal_scores: np.ndarray):
        """从正常流量学习阈值"""
        self.confidence.fit(normal_scores)

    def select_queries(
        self,
        anomaly_scores: np.ndarray,
        embeddings: np.ndarray,
    ) -> dict:
        """选择需要查询大模型的样本"""
        conf = self.confidence.estimate(anomaly_scores)
        decisions = self.confidence.categorize(conf)

        # 找出不确定的样本（标记区间）
        uncertain_mask = decisions == 1
        uncertain_idx = np.where(uncertain_mask)[0]

        if len(uncertain_idx) == 0:
            return {"query_indices": np.array([]), "decisions": decisions, "confidence": conf}

        # 在不确定样本中，按预算选择最有价值的
        budget = max(1, int(len(anomaly_scores) * self.query_budget))
        budget = min(budget, len(uncertain_idx))

        selected = self.sampler.select(
            embeddings[uncertain_idx],
            1.0 - conf[uncertain_idx],  # 不确定性 = 1 - 置信度
            budget,
        )
        query_indices = uncertain_idx[selected]

        self.query_history.extend(query_indices.tolist())
        logger.info(
            f"Active Learning: {len(query_indices)}/{len(anomaly_scores)} "
            f"({100*len(query_indices)/len(anomaly_scores):.1f}%) samples selected for LLM query"
        )

        return {
            "query_indices": query_indices,
            "decisions": decisions,
            "confidence": conf,
        }
