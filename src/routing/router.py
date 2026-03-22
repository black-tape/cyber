"""三层路由核心：L1快速分诊 → L2神经网络 → L3深度分析 + 反馈闭环"""

import logging
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("cybershield.routing")


class TemporalWindowManager:
    """滑动窗口管理器：为LSTM感知层维护时序序列

    使用环形缓冲积累流量特征，生成 [batch, window_size, features] 输入
    """

    def __init__(self, window_size: int = 10, feature_dim: int = 50):
        self.window_size = window_size
        self.feature_dim = feature_dim
        self.buffer = deque(maxlen=window_size * 100)  # 大缓冲池

    def push(self, features: np.ndarray):
        """加入新的特征帧

        Args:
            features: [n_samples, feature_dim]
        """
        for row in features:
            self.buffer.append(row)

    def get_sequences(self, batch_size: int) -> torch.Tensor:
        """返回时序序列 [batch_size, window_size, feature_dim]

        如果缓冲不足window_size，用零填充
        """
        buf = list(self.buffer)
        total = len(buf)

        if total < self.window_size:
            # 填充不足的部分
            pad = [np.zeros(self.feature_dim, dtype=np.float32)] * (self.window_size - total)
            buf = pad + buf

        # 取最近的 batch_size 个窗口（滑动）
        sequences = []
        start = max(0, len(buf) - self.window_size - batch_size + 1)
        for i in range(batch_size):
            idx = min(start + i, len(buf) - self.window_size)
            seq = buf[idx: idx + self.window_size]
            sequences.append(np.array(seq, dtype=np.float32))

        return torch.tensor(np.array(sequences), dtype=torch.float32)

    def clear(self):
        self.buffer.clear()


class ThreeLayerRouter:
    """三层调度路由器

    L1: 百炼Qwen-turbo快速分诊 (置信度>0.85直接决策)
    L2: DeepStageAgent神经网络 (PPO策略熵<0.3视为确信)
    L3: Claude/Qwen-max深度分析 (生成规则)

    L1不可用时自动跳过（容错）
    """

    def __init__(
        self,
        l1_client=None,
        agent=None,
        l3_analyzer=None,
        l1_threshold: float = 0.85,
        l2_entropy_threshold: float = 0.3,
        device: str = "cpu",
    ):
        self.l1_client = l1_client           # UnifiedLLMClient (qwen-turbo)
        self.agent = agent                    # DeepStageAgent
        self.l3_analyzer = l3_analyzer        # LLMAnalyzer
        self.l1_threshold = l1_threshold
        self.l2_entropy_threshold = l2_entropy_threshold
        self.device = torch.device(device)

        # 统计
        self.stats = {"l1_resolved": 0, "l2_resolved": 0, "l3_resolved": 0, "total": 0}

    def route_batch(
        self,
        features: np.ndarray,
        graph,
        flow_sequence: torch.Tensor = None,
        anomaly_scores: np.ndarray = None,
    ) -> dict:
        """三层路由处理一批样本

        Returns:
            decisions: [n] 0=放行 1=标记 2=阻断
            layers: [n] 每个样本由哪层决策 (1/2/3)
            l3_indices: 送到L3的样本索引
            l3_results: L3分析结果
        """
        n = len(features)
        decisions = np.full(n, -1, dtype=np.int32)  # -1=未决策
        layers = np.zeros(n, dtype=np.int32)
        confidences = np.zeros(n, dtype=np.float32)

        # === L1: 快速分诊 ===
        l1_resolved = self._layer1_triage(features, decisions, layers, confidences, anomaly_scores)
        logger.info(f"L1 resolved {l1_resolved}/{n} samples")

        # 未决样本索引
        pending = np.where(decisions == -1)[0]
        if len(pending) == 0:
            self.stats["total"] += n
            self.stats["l1_resolved"] += l1_resolved
            return self._build_result(decisions, layers, confidences, [], [])

        # === L2: Agent神经网络 ===
        l2_resolved = self._layer2_agent(
            features, graph, flow_sequence, pending, decisions, layers, confidences
        )
        logger.info(f"L2 resolved {l2_resolved}/{len(pending)} remaining samples")

        # 仍未决样本
        pending = np.where(decisions == -1)[0]
        if len(pending) == 0:
            self.stats["total"] += n
            self.stats["l1_resolved"] += l1_resolved
            self.stats["l2_resolved"] += l2_resolved
            return self._build_result(decisions, layers, confidences, [], [])

        # === L3: 深度分析 ===
        l3_results = self._layer3_deep(features, pending, decisions, layers, confidences)
        logger.info(f"L3 analyzed {len(pending)} samples")

        self.stats["total"] += n
        self.stats["l1_resolved"] += l1_resolved
        self.stats["l2_resolved"] += l2_resolved
        self.stats["l3_resolved"] += len(pending)

        return self._build_result(decisions, layers, confidences, pending.tolist(), l3_results)

    def _layer1_triage(self, features, decisions, layers, confidences, anomaly_scores):
        """L1: 快速分诊 — 用轻量LLM或启发式规则快速筛选明确样本"""
        resolved = 0

        if anomaly_scores is not None:
            # 基于异常分数的快速判断
            for i in range(len(features)):
                score = anomaly_scores[i]
                if score < 0.1:
                    # 非常正常
                    decisions[i] = 0
                    layers[i] = 1
                    confidences[i] = 0.95
                    resolved += 1
                elif score > 0.9:
                    # 非常异常
                    decisions[i] = 2
                    layers[i] = 1
                    confidences[i] = 0.95
                    resolved += 1
            if resolved > 0:
                return resolved

        # 如果有L1 LLM客户端，尝试快速分诊
        if self.l1_client is not None:
            try:
                resolved = self._l1_llm_triage(features, decisions, layers, confidences)
            except Exception as e:
                logger.warning(f"L1 LLM unavailable, skipping: {e}")

        return resolved

    def _l1_llm_triage(self, features, decisions, layers, confidences):
        """用轻量LLM做快速分类"""
        import json
        resolved = 0

        # 批量构造简要prompt
        brief = "快速判断以下网络流量是否异常，返回JSON数组，每项{\"id\":N,\"label\":0或1,\"conf\":0-1}:\n"
        for i in range(min(len(features), 20)):  # 限制每批20个
            if decisions[i] != -1:
                continue
            stats = features[i]
            brief += f"样本{i}: mean={stats.mean():.3f}, std={stats.std():.3f}, max={stats.max():.3f}\n"

        try:
            resp = self.l1_client.chat(brief)
            results = json.loads(resp) if isinstance(resp, str) else resp
            if isinstance(results, list):
                for r in results:
                    idx = r.get("id", -1)
                    conf = r.get("conf", 0)
                    if 0 <= idx < len(features) and conf >= self.l1_threshold:
                        decisions[idx] = 2 if r.get("label", 0) == 1 else 0
                        layers[idx] = 1
                        confidences[idx] = conf
                        resolved += 1
        except Exception as e:
            logger.debug(f"L1 LLM parse error: {e}")

        return resolved

    def _layer2_agent(self, features, graph, flow_sequence, pending, decisions, layers, confidences):
        """L2: DeepStageAgent神经网络决策"""
        if self.agent is None:
            return 0

        resolved = 0
        try:
            self.agent.eval()
            with torch.no_grad():
                # 准备Agent输入
                flow_features = torch.tensor(
                    features[pending], dtype=torch.float32
                ).to(self.device)

                if flow_sequence is None:
                    # 无时序数据时构造dummy序列
                    flow_sequence = flow_features.unsqueeze(1).expand(-1, 5, -1)

                # 感知
                state = self.agent.perceive(graph, flow_sequence, flow_features)

                # PPO策略输出
                logits, values = self.agent.policy(state)
                probs = F.softmax(logits, dim=-1)

                # 计算策略熵
                entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)
                actions = probs.argmax(dim=-1)

                for j, idx in enumerate(pending):
                    if entropy[j].item() < self.l2_entropy_threshold:
                        decisions[idx] = actions[j].item()
                        layers[idx] = 2
                        confidences[idx] = probs[j].max().item()
                        resolved += 1

        except Exception as e:
            logger.warning(f"L2 Agent error: {e}")

        return resolved

    def _layer3_deep(self, features, pending, decisions, layers, confidences):
        """L3: 深度LLM分析"""
        l3_results = []

        if self.l3_analyzer is not None:
            try:
                samples = [
                    {"sample_id": int(idx), "features": features[idx].tolist()}
                    for idx in pending
                ]
                l3_results = self.l3_analyzer.batch_analyze(samples)

                for j, idx in enumerate(pending):
                    if j < len(l3_results):
                        r = l3_results[j]
                        is_attack = r.get("is_attack", False)
                        decisions[idx] = 2 if is_attack else 0
                        layers[idx] = 3
                        confidences[idx] = r.get("confidence", 0.7) if isinstance(r, dict) else 0.7
            except Exception as e:
                logger.warning(f"L3 analysis error: {e}")

        # 兜底：仍未决策的标记为需要人工审查
        for idx in pending:
            if decisions[idx] == -1:
                decisions[idx] = 1  # 标记
                layers[idx] = 3
                confidences[idx] = 0.5

        return l3_results

    def _build_result(self, decisions, layers, confidences, l3_indices, l3_results):
        return {
            "decisions": decisions,
            "layers": layers,
            "confidences": confidences,
            "l3_indices": l3_indices,
            "l3_results": l3_results,
        }

    def get_stats(self) -> dict:
        total = max(self.stats["total"], 1)
        return {
            **self.stats,
            "l1_rate": self.stats["l1_resolved"] / total,
            "l2_rate": self.stats["l2_resolved"] / total,
            "l3_rate": self.stats["l3_resolved"] / total,
        }


class FeedbackLoop:
    """反馈闭环：LLM分析结果 → 增量更新模型 → L2变强

    累积LLM结果达到阈值后，触发IncrementalUpdater更新ClassifierHead
    使用MAGIC encoder将规则特征转为嵌入再喂ClassifierHead
    """

    def __init__(
        self,
        magic_model=None,
        classifier=None,
        incremental_updater=None,
        graph_builder=None,
        update_threshold: int = 50,
        device: str = "cpu",
    ):
        self.magic = magic_model
        self.classifier = classifier
        self.updater = incremental_updater
        self.graph_builder = graph_builder
        self.update_threshold = update_threshold
        self.device = torch.device(device)

        self.pending_rules = []
        self.update_count = 0

    def ingest_llm_results(self, results: list[dict]) -> dict | None:
        """吸收LLM分析结果，必要时触发更新

        Args:
            results: LLM返回的分析结果列表

        Returns:
            如果触发了更新，返回更新统计；否则返回None
        """
        for r in results:
            if isinstance(r, dict) and "rule" in r:
                self.pending_rules.append(r["rule"])

        logger.info(f"FeedbackLoop: {len(self.pending_rules)}/{self.update_threshold} rules pending")

        if len(self.pending_rules) >= self.update_threshold:
            return self._trigger_update()
        return None

    def _trigger_update(self) -> dict:
        """触发增量更新"""
        rules = self.pending_rules[:self.update_threshold]
        self.pending_rules = self.pending_rules[self.update_threshold:]

        # 从规则中提取特征和标签
        features = []
        labels = []
        for rule in rules:
            if "features" in rule and rule["features"] and "label" in rule:
                features.append(rule["features"])
                labels.append(rule["label"])

        if not features:
            logger.warning("No valid features in rules, skipping update")
            return {"status": "skipped", "reason": "no_features"}

        features_arr = np.array(features, dtype=np.float32)
        labels_arr = np.array(labels, dtype=np.int64)

        # 如果有MAGIC模型，将特征转为嵌入
        if self.magic is not None and self.graph_builder is not None:
            try:
                embeddings = self._features_to_embeddings(features_arr)
                features_arr = embeddings
            except Exception as e:
                logger.warning(f"Embedding conversion failed, using raw features: {e}")

        # 执行增量更新
        if self.updater is not None:
            stats = self.updater.update(features_arr, labels_arr)
            self.update_count += 1
            logger.info(f"FeedbackLoop update #{self.update_count}: {stats}")
            return stats

        return {"status": "no_updater"}

    def _features_to_embeddings(self, features: np.ndarray) -> np.ndarray:
        """通过MAGIC encoder将原始特征转为嵌入"""
        self.magic.eval()

        # 构建临时图
        graph = self.graph_builder._build_from_similarity(
            features, np.zeros(len(features))
        )
        graph = graph.to(self.device)

        with torch.no_grad():
            embeddings = self.magic.get_embeddings(graph).cpu().numpy()

        return embeddings

    def get_stats(self) -> dict:
        return {
            "pending_rules": len(self.pending_rules),
            "update_count": self.update_count,
            "threshold": self.update_threshold,
        }
