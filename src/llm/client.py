"""多模型统一客户端：支持 Anthropic / OpenAI / 阿里百炼(DashScope)"""

import json
import logging
import os

logger = logging.getLogger("cybershield.llm")


class UnifiedLLMClient:
    """统一大模型调用接口

    支持:
    - Anthropic Claude (anthropic)
    - OpenAI GPT (openai)
    - 阿里百炼 DashScope (dashscope)
    - OpenAI兼容接口 (openai_compatible)
    """

    def __init__(self, provider: str = "anthropic", model: str = None, **kwargs):
        self.provider = provider
        self.model = model
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.temperature = kwargs.get("temperature", 0.1)
        self._client = None
        self._extra = kwargs

    def _init_client(self):
        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()
            self.model = self.model or "claude-sonnet-4-20250514"

        elif self.provider == "openai":
            import openai
            self._client = openai.OpenAI()
            self.model = self.model or "gpt-4o"

        elif self.provider == "dashscope":
            # 阿里百炼 DashScope API (OpenAI兼容模式)
            import openai
            api_key = os.environ.get("DASHSCOPE_API_KEY", "")
            self._client = openai.OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            self.model = self.model or "qwen-max"

        elif self.provider == "openai_compatible":
            # 任意OpenAI兼容接口
            import openai
            self._client = openai.OpenAI(
                api_key=self._extra.get("api_key", os.environ.get("OPENAI_API_KEY", "")),
                base_url=self._extra.get("base_url", ""),
            )
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    @property
    def client(self):
        if self._client is None:
            self._init_client()
        return self._client

    def chat(self, prompt: str, system: str = None) -> str:
        """发送聊天请求"""
        if self.provider == "anthropic":
            kwargs = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system
            response = self.client.messages.create(**kwargs)
            return response.content[0].text

        else:
            # OpenAI / DashScope / 兼容接口
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = self.client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=messages,
            )
            return response.choices[0].message.content

    def chat_json(self, prompt: str, system: str = None) -> dict:
        """发送请求并解析JSON响应"""
        text = self.chat(prompt, system)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            if "```json" in text:
                json_str = text.split("```json")[1].split("```")[0]
                return json.loads(json_str)
            raise ValueError(f"Cannot parse response as JSON: {text[:200]}")


class MockLLMClient(UnifiedLLMClient):
    """Mock LLM客户端：用于测试和离线Demo，无需真实API"""

    def __init__(self, **kwargs):
        super().__init__(provider="mock", **kwargs)

    def _init_client(self):
        self._client = "mock"

    def chat(self, prompt: str, system: str = None) -> str:
        """返回模拟的分析结果"""
        import random
        is_attack = random.random() > 0.5
        confidence = round(random.uniform(0.7, 0.99), 2)
        attack_types = ["DDoS", "SQL注入", "横向移动", "C2通信", "数据窃取", "暴力破解"]

        result = {
            "is_attack": is_attack,
            "confidence": confidence,
            "attack_type": random.choice(attack_types) if is_attack else None,
            "attack_stage": random.choice(["侦察", "投递", "利用", "C2", "行动"]) if is_attack else None,
            "intent": "模拟攻击意图分析" if is_attack else "正常流量",
            "apt_match": "模拟APT匹配" if is_attack else "无匹配",
            "kill_chain": "模拟攻击链" if is_attack else "N/A",
            "rule": {
                "condition": "mock_rule",
                "action": "block" if is_attack else "monitor",
                "features": [round(random.gauss(0, 1), 3) for _ in range(16)],
                "label": 1 if is_attack else 0,
                "ttl": 3600,
            },
        }
        return json.dumps(result, ensure_ascii=False)

    def chat_json(self, prompt: str, system: str = None) -> dict:
        return json.loads(self.chat(prompt, system))


class MockBatchLLMClient(MockLLMClient):
    """支持批量分析的Mock客户端，返回数组格式"""

    def chat(self, prompt: str, system: str = None) -> str:
        import random
        import re
        # 从prompt中提取样本数量
        match = re.search(r"(\d+)个", prompt)
        count = int(match.group(1)) if match else 3

        results = []
        for i in range(count):
            is_attack = random.random() > 0.5
            results.append({
                "sample_id": i,
                "is_attack": is_attack,
                "attack_type": "模拟攻击" if is_attack else None,
                "rule": {
                    "condition": "mock_rule",
                    "action": "block" if is_attack else "monitor",
                    "features": [round(random.gauss(0, 1), 3) for _ in range(16)],
                    "label": 1 if is_attack else 0,
                    "ttl": 3600,
                },
            })
        return json.dumps(results, ensure_ascii=False)


def create_client(provider: str = "anthropic", model: str = None, mock: bool = False, **kwargs):
    """工厂函数：创建LLM客户端

    Args:
        provider: anthropic/openai/dashscope/openai_compatible
        model: 模型名称
        mock: 是否使用Mock客户端
    """
    if mock:
        return MockLLMClient(model=model, **kwargs)
    return UnifiedLLMClient(provider=provider, model=model, **kwargs)
