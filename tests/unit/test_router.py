"""三层路由集成测试：Router, FeedbackLoop, TemporalWindow, ReAct, ClassifierHead"""

import numpy as np
import pytest
import torch
from torch_geometric.data import Data


# ============ ClassifierHead ============

class TestClassifierHead:
    def test_forward_shape(self):
        from src.models.classifier import ClassifierHead
        model = ClassifierHead(latent_dim=64, hidden_dim=32, num_classes=2)
        x = torch.randn(8, 64)
        out = model(x)
        assert out.shape == (8, 2)

    def test_predict_proba(self):
        from src.models.classifier import ClassifierHead
        model = ClassifierHead()
        x = torch.randn(4, 64)
        probs = model.predict_proba(x)
        assert probs.shape == (4, 2)
        assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)


# ============ TemporalWindowManager ============

class TestTemporalWindow:
    def test_push_and_get(self):
        from src.routing.router import TemporalWindowManager
        tw = TemporalWindowManager(window_size=5, feature_dim=10)

        # Push 20 samples
        features = np.random.randn(20, 10).astype(np.float32)
        tw.push(features)

        seq = tw.get_sequences(batch_size=4)
        assert seq.shape == (4, 5, 10)

    def test_padding_when_insufficient(self):
        from src.routing.router import TemporalWindowManager
        tw = TemporalWindowManager(window_size=10, feature_dim=5)

        # Push only 3 samples (< window_size)
        tw.push(np.ones((3, 5), dtype=np.float32))
        seq = tw.get_sequences(batch_size=2)
        assert seq.shape == (2, 10, 5)
        # First 7 frames should be zero-padded
        assert seq[0, 0, 0].item() == 0.0

    def test_clear(self):
        from src.routing.router import TemporalWindowManager
        tw = TemporalWindowManager(window_size=5, feature_dim=3)
        tw.push(np.ones((10, 3), dtype=np.float32))
        tw.clear()
        assert len(tw.buffer) == 0


# ============ ThreeLayerRouter ============

def _make_graph(n=50, feat_dim=16):
    """Helper: create a simple test graph"""
    x = torch.randn(n, feat_dim)
    edge_index = torch.randint(0, n, (2, n * 3))
    y = torch.zeros(n, dtype=torch.long)
    y[n // 2:] = 1
    return Data(x=x, edge_index=edge_index, y=y)


class TestThreeLayerRouter:
    def test_route_with_anomaly_scores(self):
        from src.routing.router import ThreeLayerRouter

        router = ThreeLayerRouter(l1_threshold=0.85)
        features = np.random.randn(20, 50).astype(np.float32)
        graph = _make_graph(20)

        # Anomaly scores: some very low, some very high
        anomaly_scores = np.concatenate([
            np.full(10, 0.05),  # clearly normal
            np.full(5, 0.95),   # clearly attack
            np.full(5, 0.5),    # ambiguous
        ])

        result = router.route_batch(features, graph, anomaly_scores=anomaly_scores)

        assert "decisions" in result
        assert "layers" in result
        assert len(result["decisions"]) == 20

        # Very low anomaly → should be passed (0)
        assert (result["decisions"][:10] == 0).all()
        # Very high anomaly → should be blocked (2)
        assert (result["decisions"][10:15] == 2).all()

    def test_route_without_components(self):
        """Router should work even without L1/L2/L3 components"""
        from src.routing.router import ThreeLayerRouter
        router = ThreeLayerRouter()
        features = np.random.randn(10, 50).astype(np.float32)
        graph = _make_graph(10)
        result = router.route_batch(features, graph)
        assert len(result["decisions"]) == 10

    def test_stats(self):
        from src.routing.router import ThreeLayerRouter
        router = ThreeLayerRouter()
        features = np.random.randn(10, 50).astype(np.float32)
        graph = _make_graph(10)
        anomaly_scores = np.full(10, 0.05)  # all clearly normal
        router.route_batch(features, graph, anomaly_scores=anomaly_scores)

        stats = router.get_stats()
        assert stats["total"] == 10
        assert "l1_rate" in stats


# ============ FeedbackLoop ============

class TestFeedbackLoop:
    def test_ingest_below_threshold(self):
        from src.routing.router import FeedbackLoop
        fb = FeedbackLoop(update_threshold=10)

        rules = [{"rule": {"features": [1.0] * 16, "label": 1}} for _ in range(5)]
        result = fb.ingest_llm_results(rules)
        assert result is None  # Below threshold
        assert len(fb.pending_rules) == 5

    def test_ingest_triggers_update(self):
        from src.routing.router import FeedbackLoop
        from src.models.classifier import ClassifierHead

        classifier = ClassifierHead(latent_dim=16, hidden_dim=8)
        from src.modules.incremental.module import IncrementalUpdater
        updater = IncrementalUpdater(classifier, replay_size=100)

        fb = FeedbackLoop(
            classifier=classifier,
            incremental_updater=updater,
            update_threshold=5,
        )

        rules = [
            {"rule": {"features": [float(i)] * 16, "label": i % 2, "condition": "test"}}
            for i in range(6)
        ]
        result = fb.ingest_llm_results(rules)
        assert result is not None
        assert "new_samples" in result

    def test_stats(self):
        from src.routing.router import FeedbackLoop
        fb = FeedbackLoop(update_threshold=50)
        stats = fb.get_stats()
        assert stats["pending_rules"] == 0
        assert stats["threshold"] == 50


# ============ ReAct Loop ============

class TestReActLoop:
    def test_run_without_router(self):
        """ReAct should work with fallback when no router is set"""
        from src.reasoning.react_loop import ReActLoop
        react = ReActLoop(max_iterations=5)

        features = np.random.randn(10, 50).astype(np.float32)
        anomaly_scores = np.concatenate([np.full(5, 0.1), np.full(5, 0.9)])

        result = react.run(features=features, anomaly_scores=anomaly_scores)
        assert "decisions" in result
        assert "react_steps" in result
        assert len(result["react_steps"]) >= 2

    def test_run_with_router(self):
        from src.reasoning.react_loop import ReActLoop
        from src.routing.router import ThreeLayerRouter

        router = ThreeLayerRouter()
        react = ReActLoop(router=router)

        features = np.random.randn(10, 50).astype(np.float32)
        graph = _make_graph(10)
        anomaly_scores = np.full(10, 0.05)

        result = react.run(
            features=features, graph=graph, anomaly_scores=anomaly_scores
        )
        assert len(result["decisions"]) == 10
        assert len(result["react_steps"]) >= 2


# ============ Skills ============

class TestSkillRegistry:
    def test_register_and_list(self):
        from src.skills.base import SkillRegistry, AnomalyDetectionSkill

        registry = SkillRegistry()
        registry.register(AnomalyDetectionSkill())

        assert len(registry) == 1
        skills = registry.list_skills()
        assert skills[0]["name"] == "anomaly_detection"
        assert skills[0]["layer"] == 2

    def test_get_by_layer(self):
        from src.skills.base import (
            SkillRegistry, AnomalyDetectionSkill,
            LateralMovementSkill, DeepAnalysisSkill,
        )
        registry = SkillRegistry()
        registry.register(AnomalyDetectionSkill())
        registry.register(LateralMovementSkill())
        registry.register(DeepAnalysisSkill())

        l2_skills = registry.get_by_layer(2)
        l3_skills = registry.get_by_layer(3)
        assert len(l2_skills) == 2
        assert len(l3_skills) == 1

    def test_execute_layer_empty(self):
        from src.skills.base import SkillRegistry, AnomalyDetectionSkill
        registry = SkillRegistry()
        registry.register(AnomalyDetectionSkill())  # No model
        results = registry.execute_layer(2)
        assert "anomaly_detection" in results


# ============ MockLLMClient ============

class TestMockLLMClient:
    def test_chat_returns_json(self):
        import json
        from src.llm.client import MockLLMClient
        client = MockLLMClient()
        response = client.chat("test prompt")
        data = json.loads(response)
        assert "is_attack" in data
        assert "confidence" in data
        assert "rule" in data

    def test_chat_json(self):
        from src.llm.client import MockLLMClient
        client = MockLLMClient()
        data = client.chat_json("test")
        assert isinstance(data, dict)

    def test_create_client_mock(self):
        from src.llm.client import create_client
        client = create_client(mock=True)
        assert isinstance(client, MockLLMClient.__class__.__bases__[0].__subclasses__()[0])


# ============ Integration ============

class TestIntegration:
    def test_pipeline_mock_init(self):
        """Pipeline should initialize in mock mode without errors"""
        from src.pipeline.cybershield import CyberShieldPipeline
        pipeline = CyberShieldPipeline(mock=True)
        assert pipeline.mock is True
        assert pipeline.incremental is not None
        assert pipeline.classifier is not None
        assert len(pipeline.skill_registry) == 4

    def test_pipeline_mock_process(self):
        """Pipeline should process a batch in mock mode"""
        from src.pipeline.cybershield import CyberShieldPipeline
        pipeline = CyberShieldPipeline(mock=True)

        features = np.random.randn(30, 50).astype(np.float32)
        labels = np.array([0] * 20 + [1] * 10)

        result = pipeline.process_batch(features, labels)
        assert "decisions" in result
        assert "layers" in result
        assert len(result["decisions"]) == 30

        stats = pipeline.get_stats()
        assert stats["total_processed"] == 30
