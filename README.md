# CyberShield

面向境外APT攻击的小Agent+大模型协同防御系统

## 系统架构

```
实时流量 → L1(百炼Qwen-turbo快速分诊, ~ms) → 置信度>0.85? → 直接决策
                    ↓ 否
              L2(GNN+LSTM+AE神经网络, ~ms) → 策略熵<0.3? → 决策
                    ↓ 否
              L3(Claude/Qwen-max深度分析, ~s) → 规则生成
                    ↓
              FeedbackLoop → 累积规则 → IncrementalUpdater → L2自动进化
```

系统采用三层递进式路由架构，将流量按置信度分流处理：
- **L1 快速分诊**：轻量LLM（Qwen-turbo）毫秒级初筛，~77%流量直接决策
- **L2 神经网络**：DeepStageAgent（GNN+LSTM+AutoEncoder+PPO），处理中等难度样本
- **L3 深度分析**：大模型（Claude/Qwen-max）分析疑难样本，生成检测规则
- **反馈闭环**：L3规则自动回流，通过增量学习（LwF）更新L2，实现模型自进化

## 核心技术

| 模块 | 技术来源 | 说明 |
|------|----------|------|
| MAGIC | USENIX Security 2024 | 自监督图神经网络异常检测 |
| SDA2E | arXiv 2026 | 主动学习采样策略 |
| IL-IDS | Cybersecurity 2025 | 增量学习 + LwF知识蒸馏 |
| DeepStage | IEEE CSR 2026 | 多模态感知 + PPO策略决策 |
| ReAct循环 | — | Think→Act→Observe规则驱动决策 |

## 项目结构

```
cyber/
├── main.py                     # CLI入口 (train/detect/demo/info)
├── train.py                    # 完整训练脚本
├── webui.py                    # Gradio WebUI演示界面
├── demo_incremental.py         # 增量学习效果演示
├── compare_datasets.py         # 数据集对比工具
├── configs/
│   └── default.yaml            # 系统配置
├── src/
│   ├── routing/                # 三层路由调度
│   │   └── router.py           # ThreeLayerRouter, FeedbackLoop
│   ├── pipeline/               # 主管线
│   │   └── cybershield.py      # CyberShieldPipeline
│   ├── models/
│   │   ├── magic/              # MAGIC自监督图学习
│   │   │   ├── model.py        # GraphEncoder, GraphDecoder, MAGIC
│   │   │   └── trainer.py      # MAGICTrainer
│   │   └── classifier.py       # ClassifierHead (嵌入→分类)
│   ├── agent/
│   │   └── decision/
│   │       └── agent.py        # DeepStageAgent (GNN+LSTM+AE+PPO)
│   ├── reasoning/
│   │   └── react_loop.py       # ReAct循环决策引擎
│   ├── skills/
│   │   └── base.py             # 技能注册表 (4个内置技能)
│   ├── modules/
│   │   ├── incremental/        # 增量学习 (LwF)
│   │   └── active_learning/    # 主动学习 (SDA2E)
│   ├── llm/
│   │   ├── client.py           # LLM客户端 (Anthropic/DashScope/Mock)
│   │   └── analyzer.py         # LLM分析器
│   ├── data/
│   │   ├── graph_builder.py    # 流量→图构建
│   │   └── preprocessing.py    # 数据集预处理
│   └── utils/
│       └── config.py           # 配置加载
├── tests/
│   └── unit/                   # 单元测试
├── models/                     # 训练好的模型权重
└── environment.yml             # Conda环境配置
```

## 环境配置

```bash
# 创建conda环境
conda env create -f environment.yml
conda activate fno

# 或手动安装
conda create -n fno python=3.10
conda activate fno
pip install torch torch_geometric scikit-learn networkx pandas pyyaml matplotlib gradio plotly
```

## 快速开始

### 1. 训练模型

```bash
# 使用合成数据训练（快速验证）
python train.py --dataset synthetic

# 使用KDD Cup 99数据集训练
python train.py --dataset kdd99

# 使用CIC-IDS-2017数据集训练（需先下载数据）
python train.py --dataset cicids
```

### 2. 运行演示

```bash
# Mock模式（无需API，离线演示）
python main.py demo --mock

# 真实API模式
python main.py demo

# 查看系统架构信息
python main.py info
```

### 3. WebUI演示

```bash
python webui.py
# 打开浏览器访问 http://localhost:7860
```

WebUI提供全自动演示流程：
- 自动加载KDD Cup 99真实数据集
- 训练基线模型 → 投入新型攻击 → 增量学习 → 性能对比
- 支持上传CSV进行实时攻击检测

### 4. 增量学习演示

```bash
python demo_incremental.py
```

展示反馈闭环如何让系统自动适应新攻击：
- Phase 1: 已知攻击训练基线
- Phase 2: 新型攻击投入 → 检测率低
- Phase 3: L3分析 → 反馈闭环 → 增量更新
- Phase 4: 再次检测 → 检测率显著提升

## 支持的数据集

| 数据集 | 来源 | 说明 |
|--------|------|------|
| KDD Cup 99 | DARPA/MIT Lincoln Lab | sklearn内置，无需下载 |
| CIC-IDS-2017 | UNB | [下载地址](https://www.unb.ca/cic/datasets/ids-2017.html) |
| UNSW-NB15 | UNSW | [下载地址](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |
| 合成数据 | — | 内置生成，用于快速验证 |

## 性能指标（合成数据基准）

```
三层路由分流:
  L1 快速分诊: 77.2%    ← 大部分流量毫秒级处理
  L2 神经网络:  0.0%    ← 待优化
  L3 深度分析: 22.8%

入侵检测:
  准确率 (Accuracy):  95.6%
  精准率 (Precision): 100%   ← 零误报
  召回率 (Recall):    85.3%
  F1-Score:           0.921

MAGIC异常检测:
  AUC-ROC: 1.0000
```

## 配置说明

核心参数在 `configs/default.yaml`：

```yaml
routing:
  l1_threshold: 0.85       # L1置信度阈值
  l2_entropy_threshold: 0.3 # L2策略熵阈值

feedback:
  update_threshold: 50      # 规则累积触发增量更新

react:
  confidence_threshold: 0.8  # ReAct置信度阈值
  max_iterations: 5
```

## 技术栈

- Python 3.10 / PyTorch 2.0+ / PyTorch Geometric 2.4+
- Scikit-learn / NetworkX / Pandas
- Gradio (WebUI) / Plotly (可视化)
- Claude API / DashScope API (大模型分析)
