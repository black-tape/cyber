"""技能系统：包装现有模块为可调度的Skill单元"""

import logging
from abc import ABC, abstractmethod

import numpy as np
import torch

logger = logging.getLogger("cybershield.skills")


class Skill(ABC):
    """技能基类：每个技能封装一个检测/分析能力"""

    def __init__(self, name: str, layer: int, description: str = ""):
        self.name = name
        self.layer = layer  # 所在层 (2=神经网络层, 3=LLM层)
        self.description = description

    @abstractmethod
    def execute(self, **kwargs) -> dict:
        """执行技能，返回结果字典"""

    def __repr__(self):
        return f"Skill({self.name}, L{self.layer})"


class AnomalyDetectionSkill(Skill):
    """异常检测技能：包装MAGIC模型"""

    def __init__(self, magic_model=None):
        super().__init__(
            name="anomaly_detection",
            layer=2,
            description="MAGIC自监督图学习异常检测",
        )
        self.magic = magic_model

    def execute(self, graph=None, **kwargs) -> dict:
        if self.magic is None or graph is None:
            return {"scores": np.array([]), "embeddings": np.array([])}

        self.magic.eval()
        with torch.no_grad():
            scores = self.magic.anomaly_score(graph).cpu().numpy()
            embeddings = self.magic.get_embeddings(graph).cpu().numpy()

        return {"scores": scores, "embeddings": embeddings}


class LateralMovementSkill(Skill):
    """横向移动检测技能：包装GNNPerception"""

    def __init__(self, gnn_perception=None):
        super().__init__(
            name="lateral_movement",
            layer=2,
            description="GNN感知横向移动模式",
        )
        self.gnn = gnn_perception

    def execute(self, graph=None, **kwargs) -> dict:
        if self.gnn is None or graph is None:
            return {"graph_features": np.array([])}

        self.gnn.eval()
        with torch.no_grad():
            features = self.gnn(graph.x, graph.edge_index).cpu().numpy()

        return {"graph_features": features}


class TemporalPatternSkill(Skill):
    """时序模式检测技能：包装LSTMPerception"""

    def __init__(self, lstm_perception=None):
        super().__init__(
            name="temporal_pattern",
            layer=2,
            description="LSTM捕获攻击时序节奏",
        )
        self.lstm = lstm_perception

    def execute(self, flow_sequence=None, **kwargs) -> dict:
        if self.lstm is None or flow_sequence is None:
            return {"temporal_features": np.array([])}

        self.lstm.eval()
        with torch.no_grad():
            features = self.lstm(flow_sequence).cpu().numpy()

        return {"temporal_features": features}


class DeepAnalysisSkill(Skill):
    """深度分析技能：包装LLMAnalyzer"""

    def __init__(self, analyzer=None):
        super().__init__(
            name="deep_analysis",
            layer=3,
            description="大模型深度APT攻击分析",
        )
        self.analyzer = analyzer

    def execute(self, samples=None, **kwargs) -> dict:
        if self.analyzer is None or samples is None:
            return {"results": []}

        results = self.analyzer.batch_analyze(samples)
        return {"results": results}


class SkillRegistry:
    """技能注册中心：管理注册、查询、按层执行"""

    def __init__(self):
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill):
        self._skills[skill.name] = skill
        logger.info(f"Registered skill: {skill}")

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def get_by_layer(self, layer: int) -> list[Skill]:
        return [s for s in self._skills.values() if s.layer == layer]

    def execute_layer(self, layer: int, **kwargs) -> dict[str, dict]:
        """执行指定层的所有技能"""
        results = {}
        for skill in self.get_by_layer(layer):
            try:
                results[skill.name] = skill.execute(**kwargs)
            except Exception as e:
                logger.warning(f"Skill {skill.name} failed: {e}")
                results[skill.name] = {"error": str(e)}
        return results

    def list_skills(self) -> list[dict]:
        return [
            {"name": s.name, "layer": s.layer, "description": s.description}
            for s in self._skills.values()
        ]

    def __len__(self):
        return len(self._skills)
