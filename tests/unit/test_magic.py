"""测试MAGIC模型核心功能"""

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from src.models.magic.model import MAGIC, GraphEncoder, GraphDecoder, FeatureMasker
from src.data.graph_builder import FlowGraphBuilder


@pytest.fixture
def sample_graph():
    """创建一个测试用的小图"""
    np.random.seed(42)
    n_nodes = 50
    x = torch.randn(n_nodes, 16)
    # 随机边
    edge_src = torch.randint(0, n_nodes, (100,))
    edge_dst = torch.randint(0, n_nodes, (100,))
    edge_index = torch.stack([edge_src, edge_dst])
    y = torch.zeros(n_nodes, dtype=torch.long)
    y[40:] = 1  # 后10个是异常
    return Data(x=x, edge_index=edge_index, y=y, num_nodes=n_nodes)


@pytest.fixture
def magic_model():
    return MAGIC(in_dim=16, hidden_dim=32, latent_dim=16, num_layers=2, mask_ratio=0.4)


class TestGraphEncoder:
    def test_output_shape(self, sample_graph):
        encoder = GraphEncoder(in_dim=16, hidden_dim=32, latent_dim=16, num_layers=2)
        out = encoder(sample_graph.x, sample_graph.edge_index)
        assert out.shape == (50, 16)

    def test_forward_deterministic(self, sample_graph):
        encoder = GraphEncoder(in_dim=16, hidden_dim=32, latent_dim=16, num_layers=2)
        encoder.eval()
        with torch.no_grad():
            out1 = encoder(sample_graph.x, sample_graph.edge_index)
            out2 = encoder(sample_graph.x, sample_graph.edge_index)
        assert torch.allclose(out1, out2)


class TestFeatureMasker:
    def test_mask_ratio(self):
        masker = FeatureMasker(mask_ratio=0.4)
        x = torch.randn(100, 16)
        masked_x, mask_idx = masker.mask(x)
        assert len(mask_idx) == 40
        assert (masked_x[mask_idx] == 0).all()

    def test_unmasked_preserved(self):
        masker = FeatureMasker(mask_ratio=0.3)
        x = torch.randn(100, 16)
        masked_x, mask_idx = masker.mask(x)
        unmask = torch.ones(100, dtype=torch.bool)
        unmask[mask_idx] = False
        assert torch.allclose(masked_x[unmask], x[unmask])


class TestMAGIC:
    def test_forward(self, magic_model, sample_graph):
        recon, z = magic_model(sample_graph.x, sample_graph.edge_index)
        assert recon.shape == sample_graph.x.shape
        assert z.shape == (50, 16)

    def test_train_step(self, magic_model, sample_graph):
        result = magic_model.train_step(sample_graph)
        assert "loss" in result
        assert result["loss"].item() > 0
        assert result["loss"].requires_grad

    def test_anomaly_score(self, magic_model, sample_graph):
        scores = magic_model.anomaly_score(sample_graph)
        assert scores.shape == (50,)
        assert (scores >= 0).all()

    def test_get_embeddings(self, magic_model, sample_graph):
        emb = magic_model.get_embeddings(sample_graph)
        assert emb.shape == (50, 16)


class TestFlowGraphBuilder:
    def test_similarity_graph(self):
        builder = FlowGraphBuilder(node_features=16)
        features = np.random.randn(100, 50).astype(np.float32)
        labels = np.zeros(100, dtype=np.int64)
        graph = builder._build_from_similarity(features, labels)
        assert graph.x.shape[1] == 16
        assert graph.edge_index.shape[0] == 2
        assert graph.num_nodes == 100

    def test_temporal_graphs(self):
        builder = FlowGraphBuilder(node_features=16)
        features = np.random.randn(3000, 50).astype(np.float32)
        labels = np.zeros(3000, dtype=np.int64)
        graphs = builder.build_temporal_graphs(features, labels)
        assert len(graphs) == 3  # 3000 / 1000
