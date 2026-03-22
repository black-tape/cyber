"""测试DeepStage Agent"""

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from src.agent.decision.agent import (
    DeepStageAgent,
    GNNPerception,
    LSTMPerception,
    AutoEncoderPerception,
    ThresholdDecision,
)


@pytest.fixture
def sample_inputs():
    n_nodes = 30
    graph = Data(
        x=torch.randn(n_nodes, 16),
        edge_index=torch.randint(0, n_nodes, (2, 60)),
        num_nodes=n_nodes,
    )
    batch_size = 4
    flow_seq = torch.randn(batch_size, 10, 50)  # [batch, seq_len, features]
    flow_feat = torch.randn(batch_size, 50)
    return graph, flow_seq, flow_feat


class TestGNNPerception:
    def test_output_shape(self):
        gnn = GNNPerception(in_dim=16, hidden_dim=64)
        x = torch.randn(30, 16)
        edge_index = torch.randint(0, 30, (2, 60))
        out = gnn(x, edge_index)
        assert out.shape == (30, 64)


class TestLSTMPerception:
    def test_output_shape(self):
        lstm = LSTMPerception(in_dim=50, hidden_dim=64, num_layers=2)
        x = torch.randn(4, 10, 50)
        out = lstm(x)
        assert out.shape == (4, 64)


class TestAutoEncoderPerception:
    def test_reconstruction(self):
        ae = AutoEncoderPerception(in_dim=50, latent_dim=16)
        x = torch.randn(4, 50)
        z, recon = ae(x)
        assert z.shape == (4, 16)
        assert recon.shape == (4, 50)

    def test_anomaly_score(self):
        ae = AutoEncoderPerception(in_dim=50, latent_dim=16)
        x = torch.randn(4, 50)
        scores = ae.anomaly_score(x)
        assert scores.shape == (4,)
        assert (scores >= 0).all()


class TestThresholdDecision:
    def test_decisions(self):
        td = ThresholdDecision(block_threshold=0.9, mark_threshold=0.5)
        scores = torch.tensor([0.95, 0.7, 0.3, 0.1])
        decisions = td.decide(scores)
        assert decisions[0] == 2  # block
        assert decisions[1] == 1  # mark
        assert decisions[2] == 0  # pass
        assert decisions[3] == 0  # pass


class TestDeepStageAgent:
    def test_perceive(self, sample_inputs):
        agent = DeepStageAgent(node_feat_dim=16, flow_feat_dim=50, gnn_hidden=64, lstm_hidden=32)
        graph, flow_seq, flow_feat = sample_inputs
        state = agent.perceive(graph, flow_seq, flow_feat)
        assert state.shape == (4, 128)  # fusion_dim default

    def test_decide(self, sample_inputs):
        agent = DeepStageAgent(node_feat_dim=16, flow_feat_dim=50)
        graph, flow_seq, flow_feat = sample_inputs
        result = agent(graph, flow_seq, flow_feat)
        assert "action" in result
        assert "log_prob" in result
        assert "value" in result
        assert result["action"].shape == (4,)
