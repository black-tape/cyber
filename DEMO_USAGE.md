# CyberShield 三层路由系统 — 展示与交互指南

## 快速开始

### 1. Mock模式演示（无需API，最快）
```bash
source activate fno
cd /home/bl/cyber
python main.py demo --mock
```
**输出**: 三层路由处理1000个合成样本，展示各层解决率

### 2. 系统信息查看
```bash
python main.py info
```
**输出**: 系统架构、GPU/CPU、LLM配置

### 3. 真实API模式（需Claude/DashScope API）
```bash
# 设置环境变量
export ANTHROPIC_API_KEY="sk-..."  # 或 DASHSCOPE_API_KEY
python main.py demo
```

---

## 交互方式选项

### 选项A: CLI命令行（当前）
最简单的演示方式。

**命令**:
```bash
python main.py {command} [options]

command:
  demo    - 运行演示（生成合成数据，展示三层路由）
  train   - 训练模式（需CICIDS数据集）
  detect  - 检测模式（加载模型并监听输入）
  info    - 系统信息

options:
  --config FILE    - 配置文件路径 (default: configs/default.yaml)
  --mock           - Mock模式，无需真实API
  --device DEVICE  - 设备选择 (auto/cuda/cpu)
```

---

### 选项B: Python脚本交互（推荐深度演示）

创建 `demo_interactive.py`:

```python
from src.pipeline.cybershield import CyberShieldPipeline
import numpy as np

# 初始化
pipeline = CyberShieldPipeline(mock=True)

# 生成数据
normal = np.random.randn(300, 50) * 0.5
attack = np.random.randn(50, 50) * 2.0 + 3.0
features = np.vstack([normal, attack])
labels = np.array([0]*300 + [1]*50)

# 处理
result = pipeline.process_batch(features, labels)

# 交互分析
print("=== 三层路由分析结果 ===")
print(f"L1决策率: {(result['layers']==1).sum()/len(features)*100:.1f}%")
print(f"L2决策率: {(result['layers']==2).sum()/len(features)*100:.1f}%")
print(f"L3决策率: {(result['layers']==3).sum()/len(features)*100:.1f}%")

# 查看某个样本的详细决策
idx = 0
print(f"\n样本{idx}:")
print(f"  决策: {['放行','标记','阻断'][result['decisions'][idx]]}")
print(f"  所在层: L{result['layers'][idx]}")
print(f"  置信度: {result['confidences'][idx]:.2f}")
print(f"  异常分数: {result['anomaly_scores'][idx]:.3f}")
```

运行:
```bash
source activate fno
python demo_interactive.py
```

---

### 选项C: Web界面展示（可选进阶）

创建 `web_demo.py` (需 `pip install flask`):

```python
from flask import Flask, jsonify, request
from src.pipeline.cybershield import CyberShieldPipeline
import numpy as np
import json

app = Flask(__name__)
pipeline = CyberShieldPipeline(mock=True)

@app.route('/api/process', methods=['POST'])
def process():
    """处理一批流量"""
    data = request.json
    n_samples = data.get('n_samples', 50)
    features = np.random.randn(n_samples, 50).astype(np.float32)
    labels = np.random.randint(0, 2, n_samples)

    result = pipeline.process_batch(features, labels)

    return jsonify({
        'layers': result['layers'].tolist(),
        'decisions': result['decisions'].tolist(),
        'confidences': result['confidences'].tolist(),
        'stats': pipeline.get_stats(),
    })

@app.route('/api/stats')
def stats():
    """获取系统统计"""
    return jsonify(pipeline.get_stats())

@app.route('/')
def index():
    return '''
    <html>
    <head><title>CyberShield 三层路由演示</title></head>
    <body>
        <h1>三层路由系统演示</h1>
        <button onclick="process()">处理100个样本</button>
        <div id="result"></div>
        <script>
        async function process() {
            const res = await fetch('/api/process', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({n_samples: 100})
            });
            const data = await res.json();
            document.getElementById('result').innerHTML =
                `<pre>${JSON.stringify(data.stats, null, 2)}</pre>`;
        }
        </script>
    </body>
    </html>
    '''

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

运行:
```bash
pip install flask
python web_demo.py
# 访问 http://localhost:5000
```

---

### 选项D: Jupyter Notebook交互（最灵活）

创建 `notebook_demo.ipynb`:

```python
# Cell 1: 初始化
from src.pipeline.cybershield import CyberShieldPipeline
import numpy as np
import matplotlib.pyplot as plt

pipeline = CyberShieldPipeline(mock=True)
print("✓ Pipeline initialized")

# Cell 2: 生成并处理数据
n_samples = 500
features = np.random.randn(n_samples, 50).astype(np.float32)
labels = np.random.randint(0, 2, n_samples)
result = pipeline.process_batch(features, labels)

# Cell 3: 可视化
import matplotlib.pyplot as plt
layers = result['layers']
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 各层分布
axes[0].bar(['L1', 'L2', 'L3'],
           [(layers==i).sum() for i in [1,2,3]])
axes[0].set_title('Three-Layer Routing Distribution')

# 决策分布
decisions = result['decisions']
axes[1].bar(['Pass', 'Mark', 'Block'],
           [(decisions==i).sum() for i in [0,1,2]])
axes[1].set_title('Decision Distribution')
plt.show()

# Cell 4: 详细统计
stats = pipeline.get_stats()
print(json.dumps(stats, indent=2))
```

---

## 推荐展示流程

**5分钟快速展示**:
```bash
python main.py info           # 系统架构
python main.py demo --mock    # 三层路由演示
```

**15分钟详细演示**:
1. `python main.py info` - 解释架构
2. `python demo_interactive.py` - 交互探索
3. 修改参数并重新运行，观察效果

**30分钟深度演示**:
1. 启动Web界面
2. 展示实时处理
3. 解释反馈闭环和增量更新

---

## 关键参数调整（用于演示对比）

编辑 `configs/default.yaml`:

```yaml
# L1快速分诊的积极性
routing:
  l1_threshold: 0.9   # 更高 → L1处理更少，L3处理更多

# L2神经网络的置信度
react:
  confidence_threshold: 0.7  # 更低 → 更多使用L2

# 反馈闭环触发频率
feedback:
  update_threshold: 20  # 更少规则时触发更新
```

然后重新运行 `python main.py demo --mock` 对比效果。

---

## 演示核心亮点

| 点 | 展示方式 |
|----|---------|
| **三层路由架构** | `python main.py info` |
| **L1快速分诊** | Demo输出中的 "L1 resolved xx%" |
| **L2神经网络决策** | 查看 L2 resolved 的数量 |
| **L3深度分析** | L3生成的规则数量 |
| **反馈闭环** | 展示待处理规则数 / 已触发更新数 |
| **技能系统** | 初始化时列出的4个技能 |
| **Mock模式** | 无需API即可运行完整演示 |

---

## 常见问题

**Q**: 怎样改变样本比例？
**A**: 编辑 `main.py` 中的 `n_benign`, `n_attack`, `n_ambiguous` 变量

**Q**: 怎样展示真实L2神经网络决策？
**A**: 目前有tensor尺寸匹配问题，可在 `router.py` 第115行修改输入对齐逻辑

**Q**: 怎样展示增量更新？
**A**: 处理足够样本使其达到50条规则阈值，会自动触发

**Q**: 怎样接入真实LLM？
**A**: 设置API密钥，去掉 `--mock` 参数，改用实际provider

