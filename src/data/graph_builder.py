"""图数据构建模块：将网络流量转换为PyG图结构"""

import logging
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import Data, Batch

logger = logging.getLogger("cybershield.data")


class FlowGraphBuilder:
    """将网络流量数据构建为图结构

    节点 = IP地址（聚合特征）
    边 = IP之间的连接（流量特征）
    """

    def __init__(self, node_features: int = 16, edge_features: int = 12):
        self.node_features = node_features
        self.edge_features = edge_features

    def build_graph(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        src_ips: np.ndarray | None = None,
        dst_ips: np.ndarray | None = None,
    ) -> Data:
        """从流量特征构建单个图

        如果没有IP信息，使用特征聚类模拟节点结构。
        """
        n_flows = len(features)

        if src_ips is not None and dst_ips is not None:
            return self._build_from_ips(features, labels, src_ips, dst_ips)

        # 无IP信息时：每条流作为一个边，通过特征相似度建图
        return self._build_from_similarity(features, labels)

    def _build_from_ips(
        self, features, labels, src_ips, dst_ips
    ) -> Data:
        """基于IP地址构建图"""
        # 收集唯一IP并建立映射
        all_ips = np.unique(np.concatenate([src_ips, dst_ips]))
        ip_to_idx = {ip: i for i, ip in enumerate(all_ips)}
        num_nodes = len(all_ips)

        # 构建边索引和边特征
        edge_src = [ip_to_idx[ip] for ip in src_ips]
        edge_dst = [ip_to_idx[ip] for ip in dst_ips]
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)

        # 边特征 = 流量特征（截断或填充到 edge_features 维）
        ef = features[:, :self.edge_features]
        edge_attr = torch.tensor(ef, dtype=torch.float32)

        # 节点特征 = 该IP所有流量的聚合统计
        node_feat = np.zeros((num_nodes, self.node_features), dtype=np.float32)
        node_labels = np.zeros(num_nodes, dtype=np.int64)

        ip_flows = defaultdict(list)
        ip_labels = defaultdict(list)
        for i, (s, d) in enumerate(zip(src_ips, dst_ips)):
            ip_flows[ip_to_idx[s]].append(features[i])
            ip_flows[ip_to_idx[d]].append(features[i])
            ip_labels[ip_to_idx[s]].append(labels[i])
            ip_labels[ip_to_idx[d]].append(labels[i])

        for idx, flows in ip_flows.items():
            agg = np.array(flows)
            stats = np.concatenate([agg.mean(0), agg.std(0), [len(flows)]])
            node_feat[idx, :min(len(stats), self.node_features)] = stats[:self.node_features]
            node_labels[idx] = 1 if any(l == 1 for l in ip_labels[idx]) else 0

        return Data(
            x=torch.tensor(node_feat, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.tensor(node_labels, dtype=torch.long),
            num_nodes=num_nodes,
        )

    def _build_from_similarity(self, features: np.ndarray, labels: np.ndarray) -> Data:
        """基于特征相似度构建kNN图（无IP信息时的后备方案）"""
        n = min(len(features), 2000)  # 限制规模
        feat = features[:n]
        lab = labels[:n]

        x = torch.tensor(feat[:, :self.node_features], dtype=torch.float32)
        if feat.shape[1] < self.node_features:
            pad = torch.zeros(n, self.node_features - feat.shape[1])
            x = torch.cat([x, pad], dim=1)

        # kNN 建边 (k=10)
        k = min(10, n - 1)
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(feat)
        distances, indices = nn.kneighbors(feat)

        src_list, dst_list = [], []
        for i in range(n):
            for j in indices[i]:
                if i != j:
                    src_list.append(i)
                    dst_list.append(j)

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

        return Data(
            x=x,
            edge_index=edge_index,
            y=torch.tensor(lab, dtype=torch.long),
            num_nodes=n,
        )

    def build_temporal_graphs(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        timestamps: np.ndarray | None = None,
        window_size: int = 60,
    ) -> list[Data]:
        """按时间窗口构建动态图序列"""
        if timestamps is None:
            # 无时间戳时按固定大小分块
            chunk_size = 1000
            graphs = []
            for i in range(0, len(features), chunk_size):
                g = self._build_from_similarity(
                    features[i:i+chunk_size],
                    labels[i:i+chunk_size],
                )
                graphs.append(g)
            return graphs

        # 按时间窗口分割
        t_min, t_max = timestamps.min(), timestamps.max()
        graphs = []
        t = t_min
        while t < t_max:
            mask = (timestamps >= t) & (timestamps < t + window_size)
            if mask.sum() > 10:
                g = self._build_from_similarity(features[mask], labels[mask])
                graphs.append(g)
            t += window_size
        return graphs


def collate_graphs(graphs: list[Data]) -> Batch:
    """将多个图合并为batch"""
    return Batch.from_data_list(graphs)
