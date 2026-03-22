"""CyberShield 入口文件 — 三层路由架构"""

import argparse
import logging
import sys

from src.utils.config import get_config, setup_logging


def main():
    parser = argparse.ArgumentParser(description="CyberShield APT防御系统")
    parser.add_argument("command", choices=["train", "detect", "demo", "info"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mock", action="store_true", help="Mock模式：无需真实API")
    args = parser.parse_args()

    config = get_config(args.config)
    logger = setup_logging(config.get("pipeline", {}).get("log_level", "INFO"))

    if args.command == "info":
        print_info(config)
        return

    if args.command == "demo":
        run_demo(config, args)
        return

    if args.command == "train":
        run_training(config, args)
        return

    if args.command == "detect":
        run_detection(config, args)
        return


def print_info(config):
    """打印系统信息"""
    import torch
    print("=" * 60)
    print("  CyberShield v0.2.0 — 三层路由架构")
    print("  面向境外APT攻击的小Agent+大模型协同防御系统")
    print("=" * 60)
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {'available' if torch.cuda.is_available() else 'not available'}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  LLM Provider: {config['llm']['provider']}")
    print(f"  LLM Model: {config['llm']['model']}")
    rt_cfg = config.get("routing", {})
    print(f"  L1 Provider: {rt_cfg.get('l1_provider', 'dashscope')}")
    print(f"  L1 Model: {rt_cfg.get('l1_model', 'qwen-turbo')}")
    print("  Architecture: L1(快速分诊) → L2(神经网络) → L3(深度分析)")
    print("=" * 60)


def run_demo(config, args):
    """运行演示：三层路由 + 反馈闭环 + 技能系统"""
    import numpy as np
    import torch

    mock = args.mock
    print("\n" + "=" * 60)
    print(f"  CyberShield Demo {'[MOCK模式]' if mock else '[API模式]'}")
    print("=" * 60)

    # === 1. 生成三类合成数据 ===
    print("\n[1/5] 生成合成流量数据...")
    np.random.seed(42)

    n_benign = 700    # 70% 明确良性
    n_attack = 100    # 10% 明确恶意
    n_ambiguous = 200  # 20% 模糊

    benign = np.random.randn(n_benign, 50).astype(np.float32) * 0.3
    attack = np.random.randn(n_attack, 50).astype(np.float32) * 2.0 + 3.0
    ambiguous = np.random.randn(n_ambiguous, 50).astype(np.float32) * 1.0 + 1.0

    features = np.vstack([benign, attack, ambiguous])
    labels = np.array(
        [0] * n_benign + [1] * n_attack + [1] * (n_ambiguous // 2) + [0] * (n_ambiguous // 2)
    )

    # 打乱
    perm = np.random.permutation(len(features))
    features = features[perm]
    labels = labels[perm]

    print(f"  良性: {n_benign}  恶意: {n_attack}  模糊: {n_ambiguous}")
    print(f"  总计: {len(features)} 样本")

    # === 2. 初始化Pipeline ===
    print("\n[2/5] 初始化三层路由Pipeline...")
    from src.pipeline.cybershield import CyberShieldPipeline
    pipeline = CyberShieldPipeline(config_path=args.config, mock=mock)

    print(f"  设备: {pipeline.device}")
    print(f"  技能数: {len(pipeline.skill_registry)}")
    skills = pipeline.skill_registry.list_skills()
    for s in skills:
        print(f"    - {s['name']} (L{s['layer']}): {s['description']}")

    # === 3. 三层路由处理 ===
    print("\n[3/5] 三层路由处理中...")
    batch_size = 200
    all_decisions = []
    all_layers = []

    for i in range(0, len(features), batch_size):
        batch_feat = features[i: i + batch_size]
        batch_labels = labels[i: i + batch_size]

        result = pipeline.process_batch(batch_feat, batch_labels)
        all_decisions.extend(result["decisions"].tolist())
        all_layers.extend(result["layers"].tolist())

        batch_num = i // batch_size + 1
        total_batches = (len(features) + batch_size - 1) // batch_size
        print(f"  Batch {batch_num}/{total_batches}: "
              f"L1={int((result['layers']==1).sum())} "
              f"L2={int((result['layers']==2).sum())} "
              f"L3={int((result['layers']==3).sum())}")

    all_decisions = np.array(all_decisions)
    all_layers = np.array(all_layers)

    # === 4. 结果统计 ===
    print("\n[4/5] 结果统计")
    print("-" * 40)

    # 各层处理比例
    total = len(all_layers)
    l1_count = (all_layers == 1).sum()
    l2_count = (all_layers == 2).sum()
    l3_count = (all_layers == 3).sum()

    print(f"  L1 快速分诊:  {l1_count:4d} ({l1_count/total*100:5.1f}%)")
    print(f"  L2 神经网络:  {l2_count:4d} ({l2_count/total*100:5.1f}%)")
    print(f"  L3 深度分析:  {l3_count:4d} ({l3_count/total*100:5.1f}%)")
    print("-" * 40)

    # 决策分布
    passed = (all_decisions == 0).sum()
    marked = (all_decisions == 1).sum()
    blocked = (all_decisions == 2).sum()

    print(f"  放行: {passed:4d} ({passed/total*100:5.1f}%)")
    print(f"  标记: {marked:4d} ({marked/total*100:5.1f}%)")
    print(f"  阻断: {blocked:4d} ({blocked/total*100:5.1f}%)")
    print("-" * 40)

    # === 5. 反馈闭环 ===
    print("\n[5/5] 反馈闭环状态")
    stats = pipeline.get_stats()
    fb = stats.get("feedback", {})
    print(f"  待处理规则: {fb.get('pending_rules', 0)}/{fb.get('threshold', 50)}")
    print(f"  已触发更新: {fb.get('update_count', 0)} 次")
    print(f"  增量更新数: {stats.get('incremental_updates', 0)}")

    # 路由器统计
    rt = stats.get("router", {})
    print(f"\n  路由器累计统计:")
    print(f"    L1解决率: {rt.get('l1_rate', 0)*100:.1f}%")
    print(f"    L2解决率: {rt.get('l2_rate', 0)*100:.1f}%")
    print(f"    L3解决率: {rt.get('l3_rate', 0)*100:.1f}%")

    print("\n" + "=" * 60)
    print("  Demo 完成! 三层路由系统工作正常。")
    if not mock:
        print("  提示: 使用 --mock 可在无API环境下运行")
    print("=" * 60)


def run_training(config, args):
    """训练Pipeline"""
    from src.pipeline.cybershield import CyberShieldPipeline
    pipeline = CyberShieldPipeline(args.config, mock=args.mock)
    print("Training mode - 请确保 data/raw/ 中有CICIDS数据集")
    print("运行 python main.py demo --mock 进行功能验证")


def run_detection(config, args):
    """检测模式"""
    from src.pipeline.cybershield import CyberShieldPipeline
    pipeline = CyberShieldPipeline(args.config, mock=args.mock)
    print("Detection mode - 加载模型并等待输入...")


if __name__ == "__main__":
    main()
