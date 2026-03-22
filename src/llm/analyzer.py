"""大模型深度分析模块：攻击意图分析、手法识别、规则生成"""

import json
import logging
from dataclasses import dataclass

logger = logging.getLogger("cybershield.llm")


# ============ Prompt模板 ============

ANALYZE_PROMPT = """你是一位网络安全专家，专门分析APT攻击。

## 任务
分析以下可疑网络流量样本，给出专业判断。

## 可疑流量特征
{features}

## 要求
请按以下JSON格式严格返回（不要返回其他内容）：
{{
  "is_attack": true/false,
  "confidence": 0.0-1.0,
  "attack_type": "攻击类型名称或null",
  "attack_stage": "侦察/武器化/投递/利用/安装/C2/行动 或 null",
  "intent": "攻击意图分析",
  "apt_match": "与已知APT组织(APT41/TA410等)的手法匹配度和依据",
  "kill_chain": "攻击链推断：此行为在完整攻击中的位置",
  "rule": {{
    "condition": "检测条件描述",
    "action": "block/alert/monitor",
    "features": [关键特征值列表],
    "label": 0或1,
    "ttl": 3600
  }}
}}"""

BATCH_ANALYZE_PROMPT = """你是一位网络安全专家。

## 任务
批量分析以下{count}个可疑样本，为每个生成检测规则。

## 样本列表
{samples}

## 要求
返回JSON数组，每个元素格式：
{{
  "sample_id": 样本编号,
  "is_attack": true/false,
  "attack_type": "类型",
  "rule": {{
    "condition": "检测条件",
    "action": "block/alert/monitor",
    "features": [特征值],
    "label": 0或1,
    "ttl": 3600
  }}
}}"""


@dataclass
class AnalysisResult:
    is_attack: bool
    confidence: float
    attack_type: str | None
    attack_stage: str | None
    intent: str
    apt_match: str
    kill_chain: str
    rule: dict


class LLMAnalyzer:
    """大模型深度分析器"""

    def __init__(self, provider: str = "anthropic", model: str = "claude-sonnet-4-20250514",
                 max_tokens: int = 4096, temperature: float = 0.1, max_retries: int = 3):
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self._client = None

    def _get_client(self):
        if self._client is None:
            if self.provider == "anthropic":
                import anthropic
                self._client = anthropic.Anthropic()
            else:
                import openai
                self._client = openai.OpenAI()
        return self._client

    def analyze(self, features: list | dict) -> AnalysisResult:
        """分析单个可疑样本"""
        prompt = ANALYZE_PROMPT.format(features=json.dumps(features, ensure_ascii=False))

        for attempt in range(self.max_retries):
            try:
                response = self._call_llm(prompt)
                result = self._parse_response(response)
                logger.info(f"LLM analysis: attack={result.is_attack}, type={result.attack_type}")
                return result
            except Exception as e:
                logger.warning(f"Analysis attempt {attempt+1} failed: {e}")
                if attempt == self.max_retries - 1:
                    raise

    def batch_analyze(self, samples: list[dict]) -> list[dict]:
        """批量分析多个样本"""
        samples_text = "\n".join(
            f"样本{i+1}: {json.dumps(s, ensure_ascii=False)}"
            for i, s in enumerate(samples)
        )
        prompt = BATCH_ANALYZE_PROMPT.format(count=len(samples), samples=samples_text)

        response = self._call_llm(prompt)
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # 尝试从markdown代码块中提取
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0]
                return json.loads(json_str)
            raise

    def _call_llm(self, prompt: str) -> str:
        client = self._get_client()

        if self.provider == "anthropic":
            response = client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        else:
            response = client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content

    def _parse_response(self, text: str) -> AnalysisResult:
        """解析LLM返回的JSON"""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            if "```json" in text:
                json_str = text.split("```json")[1].split("```")[0]
                data = json.loads(json_str)
            else:
                raise ValueError(f"Cannot parse LLM response as JSON: {text[:200]}")

        return AnalysisResult(
            is_attack=data.get("is_attack", False),
            confidence=data.get("confidence", 0.0),
            attack_type=data.get("attack_type"),
            attack_stage=data.get("attack_stage"),
            intent=data.get("intent", ""),
            apt_match=data.get("apt_match", ""),
            kill_chain=data.get("kill_chain", ""),
            rule=data.get("rule", {}),
        )


class RuleGenerator:
    """将分析结果转化为可执行规则"""

    def __init__(self):
        self.rules = []

    def add_from_analysis(self, result: AnalysisResult):
        if result.rule:
            self.rules.append(result.rule)

    def add_from_batch(self, results: list[dict]):
        for r in results:
            if "rule" in r:
                self.rules.append(r["rule"])

    def get_training_samples(self) -> tuple[list, list]:
        """将规则转换为训练样本"""
        features = [r["features"] for r in self.rules if "features" in r and r["features"]]
        labels = [r.get("label", 1) for r in self.rules if "features" in r and r["features"]]
        return features, labels

    def export(self, path: str):
        """导出规则库"""
        with open(path, "w") as f:
            json.dump(self.rules, f, indent=2, ensure_ascii=False)
