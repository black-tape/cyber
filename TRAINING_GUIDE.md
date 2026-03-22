"""快速使用真实数据集的方案"""

# ============================================================
# 方案1: 快速测试（当前已完成 ✓）
# ============================================================

"""
已训练的模型位置: models/
- models/magic.pt        ← MAGIC异常检测模型
- models/agent.pt        ← DeepStageAgent决策网络
- models/classifier.pt   ← ClassifierHead分类头
- models/eval_report.json ← 训练评估报告
"""

# 查看训练结果
# cat models/eval_report.json

# ============================================================
# 方案2: 使用CICIDS2017数据集 (需下载)
# ============================================================

"""
步骤1: 下载CICIDS2017
  URL: https://www.unb.ca/cic/datasets/ids-2017.html

  或用Kaggle:
    pip install kaggle
    kaggle datasets download -d chetankaggle/ids2017 -p data/raw/
    unzip data/raw/ids2017.zip -d data/raw/

步骤2: 训练并评估
  source activate fno
  python train.py --dataset cicids

步骤3: 查看结果
  cat models/eval_report.json
"""

# ============================================================
# 方案3: 使用UNSW-NB15数据集
# ============================================================

"""
步骤1: 下载数据集
  URL: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/
  下载 UNSW_NB15_training-set.csv 到项目根目录

步骤2: 训练
  source activate fno
  python train.py --dataset unsw

结果: models/eval_report.json
"""

# ============================================================
# 方案4: 快速对比实验
# ============================================================

"""
# 运行多个数据集的对比

source activate fno

# 合成数据 (已完成)
python train.py --dataset synthetic

# 保存结果
cp models/eval_report.json results_synthetic.json

# CICIDS
python train.py --dataset cicids
cp models/eval_report.json results_cicids.json

# UNSW
python train.py --dataset unsw
cp models/eval_report.json results_unsw.json

# 对比脚本
python compare_results.py
"""

# ============================================================
# 当前训练结果摘要 (SYNTHETIC)
# ============================================================

"""
数据集: 合成数据 (5000样本 70%正常 30%攻击)
训练样本: 3500  验证样本: 750  测试样本: 750

模型性能:
  ✓ MAGIC异常检测
    - Final Loss: 0.4884
    - AUC-ROC: 1.0000

  ✓ 三层路由决策
    - L1快速分诊: 77.2% (579/750)
    - L3深度分析: 22.8% (171/750)

  ✓ 入侵检测能力
    - 准确率 (Accuracy):  95.6%
    - 精准率 (Precision): 100% (零误报)
    - 召回率 (Recall):    85.3% (检出率)
    - F1-Score:          0.921

  ✓ 决策置信度
    - 平均置信度: 0.9118
    - 高置信度(>0.8): 95.6%

模型已保存: models/
  - magic.pt
  - agent.pt
  - classifier.pt
  - rules.json
"""
