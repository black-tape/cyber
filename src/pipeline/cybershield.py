"""CyberShield完整Pipeline：三层路由 + 反馈闭环 + 技能系统 + ReAct循环"""

import logging
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.preprocessing import CICIDSPreprocessor
from src.data.graph_builder import FlowGraphBuilder
from src.models.magic.model import MAGIC
from src.models.magic.trainer import MAGICTrainer
from src.models.classifier import ClassifierHead
from src.modules.active_learning.module import ActiveLearningModule
from src.modules.incremental.module import IncrementalUpdater
from src.agent.decision.agent import DeepStageAgent
from src.llm.analyzer import LLMAnalyzer, RuleGenerator
from src.llm.client import UnifiedLLMClient, MockLLMClient, create_client
from src.routing.router import ThreeLayerRouter, TemporalWindowManager, FeedbackLoop
from src.skills.base import (
    SkillRegistry, AnomalyDetectionSkill, LateralMovementSkill,
    TemporalPatternSkill, DeepAnalysisSkill,
)
from src.reasoning.react_loop import ReActLoop

logger = logging.getLogger("cybershield")


class CyberShieldPipeline:
    """CyberShield主Pipeline — 三层路由架构

    流量 → L1(Qwen快速分诊) → 明确的直接决策
               ↓ 不确定
          L2(GNN+LSTM+AE神经网络) → 较确定的决策
               ↓ 仍不确定
          L3(Claude/Qwen-max深度分析) → 规则生成
               ↓
          FeedbackLoop → 增量更新模型 → L2变强
    """

    def __init__(self, config_path: str = "configs/default.yaml", mock: bool = False):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mock = mock
        self._init_modules()
        self.stats = {
            "total_processed": 0,
            "blocked": 0,
            "marked": 0,
            "passed": 0,
            "llm_queries": 0,
            "incremental_updates": 0,
        }

    def _init_modules(self):
        cfg = self.config
        device_str = str(self.device)

        # === 数据处理 ===
        self.preprocessor = CICIDSPreprocessor(
            cfg["data"]["raw_dir"], cfg["data"]["processed_dir"]
        )
        self.graph_builder = FlowGraphBuilder(
            cfg["graph"]["node_features"], cfg["graph"]["edge_features"]
        )

        # === MAGIC检测模型 ===
        self.magic = MAGIC(
            in_dim=cfg["graph"]["node_features"],
            hidden_dim=cfg["magic"]["hidden_dim"],
            latent_dim=cfg["magic"]["latent_dim"],
            num_layers=cfg["magic"]["num_layers"],
            mask_ratio=cfg["magic"]["mask_ratio"],
        ).to(self.device)

        # === ClassifierHead + IncrementalUpdater ===
        fb_cfg = cfg.get("feedback", {})
        self.classifier = ClassifierHead(
            latent_dim=cfg["magic"]["latent_dim"],
            hidden_dim=fb_cfg.get("classifier_hidden", 32),
        ).to(self.device)

        inc_cfg = cfg["incremental"]
        self.incremental = IncrementalUpdater(
            model=self.classifier,
            lr=0.0001,
            lwf_alpha=inc_cfg["lwf_alpha"],
            replay_size=inc_cfg["replay_buffer_size"],
            device=device_str,
        )

        # === 主动学习 ===
        al_cfg = cfg["active_learning"]
        self.active_learner = ActiveLearningModule(
            confidence_high=al_cfg["confidence_high"],
            confidence_low=al_cfg["confidence_low"],
            query_budget=al_cfg["query_budget"],
            diversity_weight=al_cfg["diversity_weight"],
        )

        # === 决策Agent ===
        ag_cfg = cfg["agent"]
        self.agent = DeepStageAgent(
            node_feat_dim=cfg["graph"]["node_features"],
            flow_feat_dim=cfg.get("temporal", {}).get("feature_dim", 50),
            gnn_hidden=ag_cfg["gnn_hidden"],
            lstm_hidden=ag_cfg["lstm_hidden"],
        ).to(self.device)

        # === 大模型分析 (L3) ===
        llm_cfg = cfg["llm"]
        if self.mock:
            self.llm_analyzer = LLMAnalyzer(
                provider="mock", model="mock",
                max_tokens=llm_cfg["max_tokens"],
                temperature=llm_cfg["temperature"],
            )
            # Mock时替换analyzer内部的LLM调用
            mock_client = MockLLMClient()
            self.llm_analyzer._client = mock_client
            self.llm_analyzer._get_client = lambda: mock_client
        else:
            self.llm_analyzer = LLMAnalyzer(
                provider=llm_cfg["provider"],
                model=llm_cfg["model"],
                max_tokens=llm_cfg["max_tokens"],
                temperature=llm_cfg["temperature"],
            )
        self.rule_generator = RuleGenerator()

        # === L1 快速分诊客户端 ===
        rt_cfg = cfg.get("routing", {})
        if self.mock:
            self.l1_client = MockLLMClient()
        else:
            try:
                self.l1_client = create_client(
                    provider=rt_cfg.get("l1_provider", "dashscope"),
                    model=rt_cfg.get("l1_model", "qwen-turbo"),
                )
            except Exception as e:
                logger.warning(f"L1 client init failed, will skip L1: {e}")
                self.l1_client = None

        # === 时序窗口管理器 ===
        tmp_cfg = cfg.get("temporal", {})
        self.temporal_manager = TemporalWindowManager(
            window_size=tmp_cfg.get("window_size", 10),
            feature_dim=tmp_cfg.get("feature_dim", 50),
        )

        # === 三层路由器 ===
        self.router = ThreeLayerRouter(
            l1_client=self.l1_client,
            agent=self.agent,
            l3_analyzer=self.llm_analyzer,
            l1_threshold=rt_cfg.get("l1_threshold", 0.85),
            l2_entropy_threshold=rt_cfg.get("l2_entropy_threshold", 0.3),
            device=device_str,
        )

        # === 反馈闭环 ===
        self.feedback_loop = FeedbackLoop(
            magic_model=self.magic,
            classifier=self.classifier,
            incremental_updater=self.incremental,
            graph_builder=self.graph_builder,
            update_threshold=fb_cfg.get("update_threshold", 50),
            device=device_str,
        )

        # === 技能注册 ===
        self.skill_registry = SkillRegistry()
        self.skill_registry.register(AnomalyDetectionSkill(self.magic))
        self.skill_registry.register(LateralMovementSkill(self.agent.gnn))
        self.skill_registry.register(TemporalPatternSkill(self.agent.lstm))
        self.skill_registry.register(DeepAnalysisSkill(self.llm_analyzer))

        # === ReAct循环 ===
        react_cfg = cfg.get("react", {})
        self.react_loop = ReActLoop(
            router=self.router,
            skill_registry=self.skill_registry,
            max_iterations=react_cfg.get("max_iterations", 5),
            confidence_threshold=react_cfg.get("confidence_threshold", 0.8),
        )

        logger.info(
            f"CyberShield initialized on {self.device} "
            f"(mock={self.mock}, skills={len(self.skill_registry)})"
        )

    def train_magic(self, train_graphs, val_graphs, epochs: int | None = None):
        """训练MAGIC模型"""
        from torch_geometric.loader import DataLoader

        epochs = epochs or self.config["magic"]["epochs"]
        batch_size = self.config["magic"]["batch_size"]

        train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_graphs, batch_size=batch_size)

        trainer = MAGICTrainer(
            self.magic, lr=self.config["magic"]["learning_rate"]
        )
        history = trainer.train(train_loader, val_loader, epochs)
        logger.info("MAGIC training complete")
        return history

    def process_batch(self, features: np.ndarray, labels: np.ndarray = None) -> dict:
        """处理一批流量数据 — 三层路由 + ReAct循环

        Returns:
            decisions: 0=放行, 1=标记, 2=阻断
            layers: 每个样本由哪层决策
            confidences: 置信度
            l3_results: L3分析结果
        """
        # 1. 推入时序窗口
        self.temporal_manager.push(features)

        # 2. 构建图
        graph = self.graph_builder._build_from_similarity(
            features, labels if labels is not None else np.zeros(len(features))
        )
        graph = graph.to(self.device)

        # 3. MAGIC异常检测（预计算，供L1快速分诊）
        self.magic.eval()
        with torch.no_grad():
            anomaly_scores = self.magic.anomaly_score(graph).cpu().numpy()

        # 4. 获取时序序列
        flow_sequence = self.temporal_manager.get_sequences(len(features)).to(self.device)

        # 5. ReAct循环 → 三层路由
        result = self.react_loop.run(
            features=features,
            graph=graph,
            flow_sequence=flow_sequence,
            anomaly_scores=anomaly_scores,
        )

        # 6. 统计
        decisions = result["decisions"]
        self.stats["total_processed"] += len(features)
        self.stats["blocked"] += int((decisions == 2).sum())
        self.stats["marked"] += int((decisions == 1).sum())
        self.stats["passed"] += int((decisions == 0).sum())
        self.stats["llm_queries"] += len(result.get("l3_indices", []))

        # 7. 反馈闭环
        l3_results = result.get("l3_results", [])
        if l3_results:
            update_stats = self.feedback_loop.ingest_llm_results(l3_results)
            if update_stats and update_stats.get("status") != "skipped":
                self.stats["incremental_updates"] += 1

        result["anomaly_scores"] = anomaly_scores
        return result

    def process_feedback(self, results: list[dict]) -> dict | None:
        """手动触发反馈处理"""
        return self.feedback_loop.ingest_llm_results(results)

    def query_llm(self, features: np.ndarray, indices: np.ndarray) -> list[dict]:
        """将不确定样本发送给大模型分析"""
        if len(indices) == 0:
            return []

        samples = [
            {"sample_id": int(i), "features": features[i].tolist()}
            for i in indices
        ]
        results = self.llm_analyzer.batch_analyze(samples)
        self.rule_generator.add_from_batch(results)
        return results

    def get_stats(self) -> dict:
        total = max(self.stats["total_processed"], 1)
        router_stats = self.router.get_stats()
        feedback_stats = self.feedback_loop.get_stats()
        return {
            **self.stats,
            "block_rate": self.stats["blocked"] / total,
            "query_rate": self.stats["llm_queries"] / total,
            "rules_generated": len(self.rule_generator.rules),
            "router": router_stats,
            "feedback": feedback_stats,
        }

    def save(self, path: str = "models/"):
        """保存所有模型"""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        torch.save(self.magic.state_dict(), p / "magic.pt")
        torch.save(self.agent.state_dict(), p / "agent.pt")
        torch.save(self.classifier.state_dict(), p / "classifier.pt")
        self.rule_generator.export(str(p / "rules.json"))
        logger.info(f"Models saved to {path}")

    def load(self, path: str = "models/"):
        """加载所有模型"""
        p = Path(path)
        if (p / "magic.pt").exists():
            self.magic.load_state_dict(torch.load(p / "magic.pt", map_location=self.device))
        if (p / "agent.pt").exists():
            self.agent.load_state_dict(torch.load(p / "agent.pt", map_location=self.device))
        if (p / "classifier.pt").exists():
            self.classifier.load_state_dict(torch.load(p / "classifier.pt", map_location=self.device))
        logger.info(f"Models loaded from {path}")
