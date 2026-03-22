"""完整训练和测试脚本：支持开源数据集 + 三层路由评估"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

logger = logging.getLogger("cybershield.train")


def setup_logging():
    """配置日志"""
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(name)s %(levelname)s: %(message)s")
    )
    logger.addHandler(handler)
    return logger


def load_cicids_dataset(data_dir: str = "data/raw"):
    """加载CICIDS2017数据集

    下载: https://www.unb.ca/cic/datasets/ids-2017.html
    或本地Mock数据
    """
    from src.data.preprocessing import CICIDSPreprocessor

    logger.info(f"Loading CICIDS from {data_dir}...")

    # 如果raw目录为空，使用合成数据代替
    raw_path = Path(data_dir)
    if not (raw_path / "*.csv").exists() or len(list(raw_path.glob("*.csv"))) == 0:
        logger.warning(f"No CSV files in {data_dir}, using synthetic data instead")
        return _generate_synthetic_dataset(n_samples=5000)

    preprocessor = CICIDSPreprocessor(data_dir, "data/processed")
    X, y = preprocessor.process()
    return X, y


def load_unsw_dataset(data_file: str = "UNSW_NB15_training-set.csv"):
    """加载UNSW-NB15数据集

    下载: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/
    """
    logger.info(f"Loading UNSW-NB15 from {data_file}...")

    try:
        import pandas as pd
        df = pd.read_csv(data_file)

        # 标准UNSW列名
        X = df.drop(['label'], axis=1).astype(np.float32).values
        y = (df['label'] != 'Normal').astype(np.int64).values

        return X, y
    except FileNotFoundError:
        logger.warning(f"Dataset not found: {data_file}, using synthetic data")
        return _generate_synthetic_dataset(n_samples=5000)


def _generate_synthetic_dataset(n_samples: int = 5000):
    """生成合成入侵检测数据集

    70% 正常, 30% 攻击
    """
    np.random.seed(42)
    n_normal = int(n_samples * 0.7)
    n_attack = n_samples - n_normal

    # 50个特征
    normal = np.random.randn(n_normal, 50).astype(np.float32) * 0.5
    attack = np.random.randn(n_attack, 50).astype(np.float32) * 2.0 + 3.0

    X = np.vstack([normal, attack])
    y = np.array([0] * n_normal + [1] * n_attack)

    # 打乱
    perm = np.random.permutation(len(X))
    X = X[perm]
    y = y[perm]

    logger.info(f"Generated synthetic dataset: {n_samples} samples (70% normal, 30% attack)")
    return X, y


def train_pipeline(config_path: str = "configs/default.yaml", dataset: str = "synthetic"):
    """训练完整的三层路由系统"""
    from src.pipeline.cybershield import CyberShieldPipeline
    from torch_geometric.loader import DataLoader

    logger.info("="*60)
    logger.info("  CyberShield 完整训练流程")
    logger.info("="*60)

    # 1. 加载数据
    logger.info("\n[1/5] 加载数据集...")
    if dataset == "cicids":
        X, y = load_cicids_dataset()
    elif dataset == "unsw":
        X, y = load_unsw_dataset()
    else:
        X, y = _generate_synthetic_dataset()

    logger.info(f"  Loaded: {len(X)} samples, {X.shape[1]} features")
    logger.info(f"  Normal: {(y==0).sum()}, Attack: {(y==1).sum()}")

    # 2. 划分数据集
    logger.info("\n[2/5] 划分数据集...")
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # 归一化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    logger.info(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 3. 初始化Pipeline
    logger.info("\n[3/5] 初始化三层路由Pipeline...")
    pipeline = CyberShieldPipeline(config_path=config_path, mock=False)
    device = pipeline.device

    # 4. 构建图并训练MAGIC
    logger.info("\n[4/5] 训练MAGIC异常检测模型...")
    from src.data.graph_builder import FlowGraphBuilder

    graph_builder = FlowGraphBuilder(
        node_features=pipeline.config["graph"]["node_features"],
        edge_features=pipeline.config["graph"]["edge_features"],
    )

    train_graphs = [
        graph_builder._build_from_similarity(X_train[i:i+100], y_train[i:i+100])
        for i in range(0, len(X_train), 100)
    ]
    val_graphs = [
        graph_builder._build_from_similarity(X_val[i:i+100], y_val[i:i+100])
        for i in range(0, len(X_val), 100)
    ]

    logger.info(f"  Built {len(train_graphs)} train graphs, {len(val_graphs)} val graphs")

    # 训练MAGIC
    magic_epochs = pipeline.config["magic"].get("epochs", 50)
    logger.info(f"  Training MAGIC for {magic_epochs} epochs...")
    history = pipeline.train_magic(train_graphs, val_graphs, epochs=magic_epochs)
    final_loss = history['val_loss'][-1] if 'val_loss' in history else history['train_loss'][-1]
    final_auc = history['val_auc'][-1] if 'val_auc' in history else 0
    logger.info(f"  Final MAGIC - Loss: {final_loss:.4f}, AUC: {final_auc:.4f}")

    # 5. 三层路由评估
    logger.info("\n[5/5] 三层路由系统评估...")
    logger.info("  处理测试集...")

    all_decisions = []
    all_layers = []
    all_confidences = []

    batch_size = 200
    for i in range(0, len(X_test), batch_size):
        batch_X = X_test[i: i + batch_size]
        batch_y = y_test[i: i + batch_size]

        result = pipeline.process_batch(batch_X, batch_y)
        all_decisions.extend(result["decisions"].tolist())
        all_layers.extend(result["layers"].tolist())
        all_confidences.extend(result["confidences"].tolist())

    all_decisions = np.array(all_decisions)
    all_layers = np.array(all_layers)
    all_confidences = np.array(all_confidences)

    # === 评估指标 ===
    logger.info("\n" + "="*60)
    logger.info("  评估结果")
    logger.info("="*60)

    # 1. 三层分布
    print(f"\n三层路由分布:")
    print(f"  L1 快速分诊: {(all_layers==1).sum():4d} ({(all_layers==1).sum()/len(all_layers)*100:5.1f}%)")
    print(f"  L2 神经网络: {(all_layers==2).sum():4d} ({(all_layers==2).sum()/len(all_layers)*100:5.1f}%)")
    print(f"  L3 深度分析: {(all_layers==3).sum():4d} ({(all_layers==3).sum()/len(all_layers)*100:5.1f}%)")

    # 2. 决策分布
    print(f"\n决策分布:")
    print(f"  放行 (0): {(all_decisions==0).sum():4d} ({(all_decisions==0).sum()/len(all_decisions)*100:5.1f}%)")
    print(f"  标记 (1): {(all_decisions==1).sum():4d} ({(all_decisions==1).sum()/len(all_decisions)*100:5.1f}%)")
    print(f"  阻断 (2): {(all_decisions==2).sum():4d} ({(all_decisions==2).sum()/len(all_decisions)*100:5.1f}%)")

    # 3. 分类性能（阻断决策作为入侵检测）
    print(f"\n入侵检测性能 (阻断=检测到攻击):")
    y_pred_binary = (all_decisions == 2).astype(int)

    tn = ((y_pred_binary == 0) & (y_test == 0)).sum()
    fp = ((y_pred_binary == 1) & (y_test == 0)).sum()
    fn = ((y_pred_binary == 0) & (y_test == 1)).sum()
    tp = ((y_pred_binary == 1) & (y_test == 1)).sum()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"  准确率 (Accuracy):  {accuracy:.4f}")
    print(f"  精准率 (Precision): {precision:.4f}")
    print(f"  召回率 (Recall):    {recall:.4f}")
    print(f"  F1-Score:          {f1:.4f}")
    print(f"  混淆矩阵: TN={tn} FP={fp} FN={fn} TP={tp}")

    # 4. 置信度分析
    print(f"\n置信度分析:")
    print(f"  平均置信度: {all_confidences.mean():.4f}")
    print(f"  置信度范围: [{all_confidences.min():.4f}, {all_confidences.max():.4f}]")

    high_conf_mask = all_confidences > 0.8
    print(f"  高置信度(>0.8): {high_conf_mask.sum()}/{len(all_confidences)} ({high_conf_mask.sum()/len(all_confidences)*100:.1f}%)")

    # 5. 保存模型和报告
    logger.info("\n保存模型和报告...")
    pipeline.save("models/")

    report = {
        "dataset": dataset,
        "n_test_samples": len(X_test),
        "routing_distribution": {
            "l1": int((all_layers==1).sum()),
            "l2": int((all_layers==2).sum()),
            "l3": int((all_layers==3).sum()),
        },
        "decision_distribution": {
            "pass": int((all_decisions==0).sum()),
            "mark": int((all_decisions==1).sum()),
            "block": int((all_decisions==2).sum()),
        },
        "detection_metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
        },
        "magic_final_loss": float(final_loss),
        "magic_final_auc": float(final_auc),
    }

    with open("models/eval_report.json", "w") as f:
        json.dump(report, f, indent=2)

    logger.info("✓ 训练完成！模型已保存到 models/")
    logger.info(f"✓ 评估报告已保存到 models/eval_report.json")

    return pipeline, report


def main():
    parser = argparse.ArgumentParser(description="CyberShield 完整训练和评估")
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "cicids", "unsw"],
        default="synthetic",
        help="数据集选择"
    )
    parser.add_argument("--config", default="configs/default.yaml", help="配置文件")
    parser.add_argument("--no-train", action="store_true", help="跳过训练，仅做评估")

    args = parser.parse_args()
    logger = setup_logging()

    if not args.no_train:
        pipeline, report = train_pipeline(args.config, args.dataset)
    else:
        logger.info("跳过训练，仅做评估")
        from src.pipeline.cybershield import CyberShieldPipeline
        pipeline = CyberShieldPipeline(config_path=args.config)
        pipeline.load("models/")


if __name__ == "__main__":
    main()
