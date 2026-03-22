"""测试主动学习和增量学习模块"""

import numpy as np
import pytest

from src.modules.active_learning.module import (
    ActiveLearningModule,
    ConfidenceEstimator,
    DiversitySampler,
)
from src.modules.incremental.module import ReplayBuffer, IncrementalUpdater


class TestConfidenceEstimator:
    def test_estimate_range(self):
        est = ConfidenceEstimator(high=0.9, low=0.5)
        scores = np.random.randn(100)
        est.fit(scores[scores < np.percentile(scores, 50)])
        conf = est.estimate(scores)
        assert conf.min() >= 0
        assert conf.max() <= 1

    def test_categorize(self):
        est = ConfidenceEstimator(high=0.9, low=0.5)
        conf = np.array([0.95, 0.7, 0.3, 0.1, 0.85])
        decisions = est.categorize(conf)
        assert decisions[0] == 0  # 高置信 → 放行
        assert decisions[1] == 1  # 中 → 标记
        assert decisions[2] == 2  # 低 → 阻断
        assert decisions[3] == 2  # 低 → 阻断


class TestDiversitySampler:
    def test_select_budget(self):
        sampler = DiversitySampler(diversity_weight=0.3)
        embeddings = np.random.randn(100, 32)
        uncertainty = np.random.rand(100)
        selected = sampler.select(embeddings, uncertainty, budget=10)
        assert len(selected) == 10
        assert len(set(selected)) == 10  # 无重复

    def test_select_small_pool(self):
        sampler = DiversitySampler()
        embeddings = np.random.randn(5, 32)
        uncertainty = np.random.rand(5)
        selected = sampler.select(embeddings, uncertainty, budget=10)
        assert len(selected) == 5


class TestActiveLearningModule:
    def test_query_budget(self):
        al = ActiveLearningModule(query_budget=0.05)
        scores = np.random.rand(1000)
        embeddings = np.random.randn(1000, 32)
        result = al.select_queries(scores, embeddings)
        assert len(result["query_indices"]) <= 50  # 5% of 1000

    def test_output_keys(self):
        al = ActiveLearningModule()
        scores = np.random.rand(100)
        embeddings = np.random.randn(100, 32)
        result = al.select_queries(scores, embeddings)
        assert "query_indices" in result
        assert "decisions" in result
        assert "confidence" in result


class TestReplayBuffer:
    def test_add_and_sample(self):
        buf = ReplayBuffer(max_size=100)
        buf.add(np.random.randn(50, 10), np.zeros(50))
        x, y = buf.sample(10)
        assert x.shape == (10, 10)
        assert len(y) == 10

    def test_max_size(self):
        buf = ReplayBuffer(max_size=20)
        buf.add(np.random.randn(50, 5), np.zeros(50))
        assert len(buf) == 20
