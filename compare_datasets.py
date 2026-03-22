"""对比多个数据集的训练结果"""

import json
from pathlib import Path
import sys


def load_report(filepath):
    """加载评估报告"""
    try:
        with open(filepath) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def print_comparison_table():
    """打印数据集对比表"""
    results_dir = Path("models")
    reports = {}

    # 寻找所有报告
    for report_file in results_dir.glob("eval_report*.json"):
        dataset = report_file.stem.replace("eval_report_", "").replace("eval_report", "synthetic")
        report = load_report(report_file)
        if report:
            reports[dataset] = report

    if not reports:
        print("❌ 未找到任何评估报告，请先运行训练:")
        print("  python train.py --dataset synthetic")
        return

    print("\n" + "="*80)
    print("  CyberShield 数据集对比结果")
    print("="*80)

    # 表头
    print(f"\n{'数据集':<12} {'样本数':<8} {'准确率':<10} {'精准率':<10} {'召回率':<10} {'F1-Score':<10}")
    print("-"*80)

    for dataset, report in sorted(reports.items()):
        metrics = report.get("detection_metrics", {})
        n_samples = report.get("n_test_samples", 0)
        accuracy = metrics.get("accuracy", 0)
        precision = metrics.get("precision", 0)
        recall = metrics.get("recall", 0)
        f1 = metrics.get("f1_score", 0)

        print(f"{dataset:<12} {n_samples:<8} {accuracy*100:>8.2f}% {precision*100:>8.2f}% {recall*100:>8.2f}% {f1:>8.4f}")

    # 详细对比
    print("\n" + "="*80)
    print("  详细对比")
    print("="*80)

    for dataset, report in sorted(reports.items()):
        print(f"\n【{dataset.upper()}】")
        print(f"  测试样本: {report['n_test_samples']}")

        routing = report.get("routing_distribution", {})
        total = sum(routing.values()) or 1
        print(f"  三层路由: L1={routing.get('l1',0)}/{total} ({routing.get('l1',0)/total*100:.1f}%), "
              f"L2={routing.get('l2',0)}/{total} ({routing.get('l2',0)/total*100:.1f}%), "
              f"L3={routing.get('l3',0)}/{total} ({routing.get('l3',0)/total*100:.1f}%)")

        metrics = report.get("detection_metrics", {})
        print(f"  准确率: {metrics.get('accuracy', 0)*100:.2f}%")
        print(f"  精准率: {metrics.get('precision', 0)*100:.2f}%")
        print(f"  召回率: {metrics.get('recall', 0)*100:.2f}%")
        print(f"  F1: {metrics.get('f1_score', 0):.4f}")

        magic_loss = report.get("magic_final_loss", 0)
        magic_auc = report.get("magic_final_auc", 0)
        print(f"  MAGIC: Loss={magic_loss:.4f}, AUC={magic_auc:.4f}")


def show_training_commands():
    """显示训练命令"""
    print("\n" + "="*80)
    print("  快速开始")
    print("="*80)
    print("""
1. 合成数据 (已完成 ✓)
   python train.py --dataset synthetic

2. CICIDS2017
   # 需先下载: https://www.unb.ca/cic/datasets/ids-2017.html
   # 解压到: data/raw/
   python train.py --dataset cicids

3. UNSW-NB15
   # 需先下载: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/
   # 放到: 项目根目录
   python train.py --dataset unsw

4. 查看结果
   python compare_datasets.py
""")


if __name__ == "__main__":
    print_comparison_table()
    show_training_commands()
