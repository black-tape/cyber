"""ReAct循环决策引擎：Think → Act → Observe 规则驱动"""

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger("cybershield.reasoning")


@dataclass
class ReActStep:
    """一次ReAct迭代的记录"""
    iteration: int
    thought: str
    action: str
    observation: str


@dataclass
class ReActResult:
    """ReAct循环的最终结果"""
    decision: str              # "terminate" / "escalate"
    layer_decided: int         # 哪层做出了最终决策
    confidence: float
    steps: list[ReActStep] = field(default_factory=list)


class ReActLoop:
    """ReAct循环：逐层决策引擎

    Think: 检查当前层结果的置信度
    Act:   决定终止/升级/调用特定技能
    Observe: 收集结果

    不用LLM推理，用规则逻辑驱动
    """

    def __init__(
        self,
        router=None,
        skill_registry=None,
        max_iterations: int = 5,
        confidence_threshold: float = 0.8,
    ):
        self.router = router
        self.skills = skill_registry
        self.max_iterations = max_iterations
        self.confidence_threshold = confidence_threshold

    def run(
        self,
        features: np.ndarray,
        graph=None,
        flow_sequence=None,
        anomaly_scores=None,
    ) -> dict:
        """执行ReAct循环处理一批样本

        Returns:
            router_result + react_trace
        """
        steps = []

        # === Iteration 1: Think — 评估输入特征 ===
        thought1 = self._think_initial(features, anomaly_scores)
        steps.append(ReActStep(
            iteration=1,
            thought=thought1,
            action="route_to_three_layer",
            observation="dispatching to three-layer router",
        ))

        # === Iteration 2: Act — 调用三层路由 ===
        if self.router is not None:
            router_result = self.router.route_batch(
                features=features,
                graph=graph,
                flow_sequence=flow_sequence,
                anomaly_scores=anomaly_scores,
            )
        else:
            # 无路由器时的回退
            router_result = self._fallback_decision(features, anomaly_scores)

        steps.append(ReActStep(
            iteration=2,
            thought="Router returned decisions",
            action="collect_results",
            observation=f"L1:{(router_result['layers']==1).sum()}, "
                       f"L2:{(router_result['layers']==2).sum()}, "
                       f"L3:{(router_result['layers']==3).sum()}",
        ))

        # === Iteration 3: Observe — 检查是否需要技能增强 ===
        low_conf_mask = router_result["confidences"] < self.confidence_threshold
        n_low = low_conf_mask.sum()

        if n_low > 0 and self.skills is not None and len(self.skills) > 0:
            thought3 = f"{n_low} samples with low confidence, running L2 skills"
            steps.append(ReActStep(
                iteration=3,
                thought=thought3,
                action="execute_l2_skills",
                observation="running anomaly_detection + lateral_movement",
            ))

            # 执行L2技能补充判断
            skill_results = self.skills.execute_layer(2, graph=graph, flow_sequence=flow_sequence)
            self._refine_with_skills(router_result, skill_results, low_conf_mask)

            steps.append(ReActStep(
                iteration=4,
                thought="Skill results integrated",
                action="finalize",
                observation=f"Refined {n_low} low-confidence decisions",
            ))
        else:
            steps.append(ReActStep(
                iteration=3,
                thought="All decisions confident enough",
                action="terminate",
                observation="No skill augmentation needed",
            ))

        router_result["react_steps"] = steps
        return router_result

    def _think_initial(self, features, anomaly_scores) -> str:
        """初始思考：评估数据特征"""
        n = len(features)
        mean_feat = features.mean()
        std_feat = features.std()

        if anomaly_scores is not None:
            high_anomaly = (anomaly_scores > 0.7).sum()
            return (
                f"Batch of {n} samples, feat_mean={mean_feat:.3f}, feat_std={std_feat:.3f}, "
                f"high_anomaly={high_anomaly}/{n}"
            )
        return f"Batch of {n} samples, feat_mean={mean_feat:.3f}, feat_std={std_feat:.3f}"

    def _fallback_decision(self, features, anomaly_scores) -> dict:
        """无路由器时的回退决策"""
        n = len(features)
        decisions = np.ones(n, dtype=np.int32)  # 默认标记
        layers = np.full(n, 1, dtype=np.int32)
        confidences = np.full(n, 0.5, dtype=np.float32)

        if anomaly_scores is not None:
            decisions[anomaly_scores < 0.3] = 0  # 低异常→放行
            decisions[anomaly_scores > 0.8] = 2  # 高异常→阻断
            confidences = 1.0 - np.abs(anomaly_scores - 0.5) * 2

        return {
            "decisions": decisions,
            "layers": layers,
            "confidences": confidences,
            "l3_indices": [],
            "l3_results": [],
        }

    def _refine_with_skills(self, router_result, skill_results, low_conf_mask):
        """用技能结果补充精细化低置信决策"""
        anomaly_result = skill_results.get("anomaly_detection", {})
        scores = anomaly_result.get("scores", np.array([]))

        if len(scores) > 0 and len(scores) == len(router_result["decisions"]):
            low_indices = np.where(low_conf_mask)[0]
            for idx in low_indices:
                if scores[idx] > 0.8:
                    router_result["decisions"][idx] = 2
                    router_result["confidences"][idx] = 0.85
                elif scores[idx] < 0.2:
                    router_result["decisions"][idx] = 0
                    router_result["confidences"][idx] = 0.85
