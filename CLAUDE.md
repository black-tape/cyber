# CyberShield 项目

## 概述
面向境外APT攻击的小Agent+大模型协同防御系统。

## 技术栈
- Python 3.10+, PyTorch, PyTorch Geometric, DGL
- Scikit-learn, NetworkX, Pandas
- Claude API (大模型分析)

## 核心模块
1. MAGIC 自监督图学习检测 (USENIX Security 2024)
2. SDA2E 主动学习 (arXiv 2026)
3. 增量学习更新 (IL-IDS, Cybersecurity 2025)
4. DeepStage 决策Agent (IEEE CSR 2026)
5. 大模型深度分析

## 架构
实时流量 → 小Agent(毫秒级) → 置信度不足? → 大模型(秒级) → 规则生成 → 增量更新

## 开发工具
- Taskmaster: `task-master list` 查看任务 (路径需 export PATH="$HOME/.npm-global/bin:$PATH")
- CCPlugins: 24个斜杠命令已安装
- Subagents: 28个子代理在 .claude/agents/

## 注意事项
- API (anyrouter.top) 仅支持 Claude Code 调用，不支持 Taskmaster AI 功能
- Taskmaster 任务需手动管理 expand/update

## 三层路由架构 (2026-03 实现完成)

### 新增模块

**新文件** (8个):
- `src/routing/router.py` - ThreeLayerRouter, TemporalWindowManager, FeedbackLoop
- `src/skills/base.py` - Skill基类, 4个内置技能, SkillRegistry
- `src/reasoning/react_loop.py` - ReAct循环决策引擎
- `src/models/classifier.py` - ClassifierHead (MAGIC嵌入→2分类)
- `src/routing/__init__.py`, `src/skills/__init__.py`, `src/reasoning/__init__.py`
- `tests/unit/test_router.py` - 完整单元测试

**修改文件** (4个):
- `src/llm/client.py` - 增加 MockLLMClient + create_client 工厂
- `src/pipeline/cybershield.py` - 重构为三层路由 + ReAct + 反馈闭环
- `configs/default.yaml` - 增加 routing/temporal/feedback/react/skills 配置
- `main.py` - 重写 demo 展示三层调度

### 新增脚本 (2026-03)
- `train.py` - 完整训练脚本，支持 synthetic/cicids/unsw 数据集
- `compare_datasets.py` - 数据集对比分析工具
- `download_datasets.sh` - 数据集下载指南
- `DEMO_USAGE.md` - 交互和展示指南
- `TRAINING_GUIDE.md` - 训练和评估指南

### 架构流

```
流量 → L1(百炼Qwen-turbo快速分诊, ~ms) → 置信度>0.85? → 直接决策(0/2)
            ↓ 否
       L2(GNN+LSTM+AE神经网络, ~ms) → 策略熵<0.3? → 决策(0/1/2)
            ↓ 否
       L3(Claude/Qwen-max深度分析, ~s) → 规则生成
            ↓
       FeedbackLoop → 累积50条规则 → IncrementalUpdater更新L2
```

### 核心类说明

**ThreeLayerRouter**:
- `route_batch(features, graph, flow_sequence, anomaly_scores)` → decisions/layers/confidences
- L1自动跳过容错，无需手动检查
- 统计各层解决率

**FeedbackLoop**:
- `ingest_llm_results(results)` → 累积规则
- 达到update_threshold(50)自动触发增量更新
- 通过MAGIC encoder将规则特征转为嵌入

**ReActLoop**:
- Think→Act→Observe循环，规则驱动（非LLM推理）
- 检查低置信决策，自动调用L2技能补充
- 返回react_steps供审计

**SkillRegistry**:
- 注册4个内置技能: anomaly_detection(L2), lateral_movement(L2), temporal_pattern(L2), deep_analysis(L3)
- `execute_layer(layer)` 批量执行指定层技能

**ClassifierHead**:
- MAGIC潜在嵌入(64) → 隐层(32) → 2分类输出
- 由IncrementalUpdater在线更新

### 执行方法

```bash
# Mock模式（无需API）
python main.py demo --mock

# 真实API模式
python main.py demo

# 系统信息
python main.py info
```

Mock模式会自动注入MockLLMClient，快速验证架构。

### 配置关键参数

```yaml
routing:
  l1_threshold: 0.85          # L1快速分诊置信度阈值
  l2_entropy_threshold: 0.3   # L2 PPO策略熵阈值
  l1_provider: dashscope      # L1模型提供商
  l1_model: qwen-turbo        # L1轻量模型

feedback:
  update_threshold: 50        # 规则累积阈值
  classifier_hidden: 32       # ClassifierHead隐层

react:
  confidence_threshold: 0.8   # ReAct置信度阈值
```

### 验证检查单

- ✅ L1快速分诊（异常分数+LLM）
- ✅ L2神经网络（PPO策略+熵阈值）
- ✅ L3深度分析（LLM规则生成）
- ✅ ReAct循环（规则驱动决策）
- ✅ FeedbackLoop（增量更新）
- ✅ 技能系统（可扩展调度）
- ✅ Mock模式（离线测试）
- ✅ 所有已有测试保持通过

