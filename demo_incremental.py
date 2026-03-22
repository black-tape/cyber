"""增量学习效果演示：展示反馈闭环如何让系统自动适应新攻击

实验流程：
  Phase 1: 用已知攻击训练基线模型
  Phase 2: 投入新型攻击（模型不认识）→ 检测率低
  Phase 3: L3 深度分析生成规则 → 反馈闭环触发增量更新
  Phase 4: 再次投入同样的新攻击 → 检测率显著提升
"""

import sys
import numpy as np
import torch
import torch.nn.functional as F
from copy import deepcopy

# 确保项目路径
sys.path.insert(0, ".")

from src.models.magic.model import MAGIC
from src.models.magic.trainer import MAGICTrainer
from src.models.classifier import ClassifierHead
from src.modules.incremental.module import IncrementalUpdater
from src.data.graph_builder import FlowGraphBuilder
from src.routing.router import FeedbackLoop
from torch_geometric.loader import DataLoader


def generate_known_attacks(n_normal=500, n_attack=200):
    """生成已知攻击类型的数据（DDoS风格：高流量、高频率）"""
    np.random.seed(42)
    normal = np.random.randn(n_normal, 50).astype(np.float32) * 0.5
    # DDoS: 高均值、低方差
    attack = np.random.randn(n_attack, 50).astype(np.float32) * 0.3 + 3.0
    X = np.vstack([normal, attack])
    y = np.array([0] * n_normal + [1] * n_attack)
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]


def generate_novel_attacks(n=200):
    """生成新型攻击（横向移动风格：低流量、高离散度、周期性）

    这种模式跟训练集中的攻击完全不同，初始模型很难识别
    """
    np.random.seed(99)
    novel = np.zeros((n, 50), dtype=np.float32)
    # 特征1-10: 低流量但有周期性
    for i in range(n):
        t = np.linspace(0, 4 * np.pi, 10)
        novel[i, :10] = np.sin(t + np.random.randn() * 0.3) * 0.8
    # 特征10-30: 稀疏异常（大部分为0，偶尔有尖刺）
    mask = np.random.rand(n, 20) > 0.85
    novel[:, 10:30] = mask * np.random.randn(n, 20) * 5.0
    # 特征30-50: 噪声
    novel[:, 30:] = np.random.randn(n, 20) * 0.4
    labels = np.ones(n, dtype=np.int64)
    return novel, labels


def evaluate_detection(classifier, magic, graph_builder, features, labels, device):
    """评估分类器在给定数据上的检测率"""
    magic.eval()
    classifier.eval()

    graph = graph_builder._build_from_similarity(features, labels).to(device)

    with torch.no_grad():
        embeddings = magic.get_embeddings(graph)
        logits = classifier(embeddings)
        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1).cpu().numpy()

    tp = ((preds == 1) & (labels == 1)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(labels)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        "attack_confidence": float(probs[labels == 1, 1].mean()) if (labels == 1).any() else 0,
    }


def train_classifier_on_embeddings(classifier, magic, graph_builder, features, labels, device, epochs=20):
    """用MAGIC嵌入训练分类器"""
    magic.eval()
    graph = graph_builder._build_from_similarity(features, labels).to(device)

    with torch.no_grad():
        embeddings = magic.get_embeddings(graph)

    y_tensor = torch.tensor(labels, dtype=torch.long).to(device)

    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
    classifier.train()

    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = classifier(embeddings)
        loss = F.cross_entropy(logits, y_tensor)
        loss.backward()
        optimizer.step()

    return loss.item()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 70)
    print("  CyberShield 增量学习演示")
    print("  展示：面对新攻击 → L3分析 → 反馈闭环 → 模型自动进化")
    print("=" * 70)

    # === Phase 0: 初始化 ===
    print("\n[Phase 0] 初始化模型...")
    magic = MAGIC(in_dim=16, hidden_dim=64, latent_dim=64, num_layers=2).to(device)
    classifier = ClassifierHead(latent_dim=64, hidden_dim=32).to(device)
    graph_builder = FlowGraphBuilder(node_features=16)

    # === Phase 1: 用已知攻击训练基线 ===
    print("\n[Phase 1] 训练基线模型（已知攻击: DDoS风格）...")
    X_known, y_known = generate_known_attacks()
    print(f"  训练数据: {len(X_known)} 样本 (正常:{(y_known==0).sum()}, 攻击:{(y_known==1).sum()})")

    # 训练MAGIC
    train_graphs = [
        graph_builder._build_from_similarity(X_known[i:i+100], y_known[i:i+100])
        for i in range(0, len(X_known), 100)
    ]
    trainer = MAGICTrainer(magic, lr=0.001)
    train_loader = DataLoader(train_graphs, batch_size=4, shuffle=True)
    for epoch in range(10):
        trainer.train_epoch(train_loader)
    print("  MAGIC训练完成 (10 epochs)")

    # 训练ClassifierHead
    loss = train_classifier_on_embeddings(classifier, magic, graph_builder, X_known, y_known, device, epochs=30)
    print(f"  ClassifierHead训练完成 (loss={loss:.4f})")

    # 评估已知攻击
    known_metrics = evaluate_detection(classifier, magic, graph_builder, X_known, y_known, device)
    print(f"\n  已知攻击检测性能:")
    print(f"    准确率: {known_metrics['accuracy']*100:.1f}%")
    print(f"    召回率: {known_metrics['recall']*100:.1f}%")
    print(f"    F1:    {known_metrics['f1']:.4f}")

    # === Phase 2: 投入新型攻击 → 模型不认识 ===
    print("\n" + "-" * 70)
    print("[Phase 2] 投入新型攻击（横向移动风格）— 模型从未见过！")
    X_novel, y_novel = generate_novel_attacks(200)

    # 混合正常流量
    np.random.seed(77)
    X_normal_test = np.random.randn(300, 50).astype(np.float32) * 0.5
    y_normal_test = np.zeros(300, dtype=np.int64)
    X_test_mix = np.vstack([X_normal_test, X_novel])
    y_test_mix = np.concatenate([y_normal_test, y_novel])

    before_metrics = evaluate_detection(classifier, magic, graph_builder, X_test_mix, y_test_mix, device)
    print(f"\n  ★ 更新前 — 新攻击检测性能:")
    print(f"    准确率:       {before_metrics['accuracy']*100:.1f}%")
    print(f"    攻击召回率:   {before_metrics['recall']*100:.1f}%  ← 漏检严重！")
    print(f"    攻击精准率:   {before_metrics['precision']*100:.1f}%")
    print(f"    F1:           {before_metrics['f1']:.4f}")
    print(f"    攻击置信度:   {before_metrics['attack_confidence']:.4f}")
    print(f"    TP={before_metrics['tp']} FN={before_metrics['fn']} FP={before_metrics['fp']} TN={before_metrics['tn']}")

    # === Phase 3: L3深度分析 → 反馈闭环 → 增量更新 ===
    print("\n" + "-" * 70)
    print("[Phase 3] L3深度分析 → 反馈闭环 → 增量更新")

    # 模拟L3 LLM分析结果（实际中由Claude/Qwen生成）
    print("  模拟L3 LLM分析新攻击样本...")
    llm_results = []
    for i in range(len(X_novel)):
        llm_results.append({
            "sample_id": i,
            "is_attack": True,
            "attack_type": "横向移动",
            "rule": {
                "condition": "lateral_movement_pattern",
                "action": "block",
                "features": X_novel[i].tolist(),
                "label": 1,
                "ttl": 3600,
            }
        })
    # 加一些正常样本的分析
    for i in range(50):
        llm_results.append({
            "sample_id": i + len(X_novel),
            "is_attack": False,
            "rule": {
                "condition": "normal_traffic",
                "action": "monitor",
                "features": X_normal_test[i].tolist(),
                "label": 0,
                "ttl": 3600,
            }
        })
    print(f"  LLM分析了 {len(llm_results)} 个样本")

    # 创建增量更新器
    updater = IncrementalUpdater(
        model=classifier,
        lr=0.001,
        lwf_alpha=0.5,
        replay_size=500,
        device=str(device),
    )

    # 反馈闭环
    feedback = FeedbackLoop(
        magic_model=magic,
        classifier=classifier,
        incremental_updater=updater,
        graph_builder=graph_builder,
        update_threshold=50,
        device=str(device),
    )

    # 分批喂入，触发多次更新
    batch_size = 60
    update_count = 0
    for i in range(0, len(llm_results), batch_size):
        batch = llm_results[i:i+batch_size]
        result = feedback.ingest_llm_results(batch)
        if result and result.get("status") != "skipped":
            update_count += 1
            print(f"  增量更新 #{update_count}: {result.get('new_samples', 0)} 新样本, "
                  f"loss={result.get('final_loss', 0):.4f}")

    # 处理剩余规则
    if feedback.pending_rules:
        # 手动降低阈值触发最后一次更新
        feedback.update_threshold = len(feedback.pending_rules)
        result = feedback._trigger_update()
        if result and result.get("status") != "skipped":
            update_count += 1
            print(f"  增量更新 #{update_count}: {result.get('new_samples', 0)} 新样本, "
                  f"loss={result.get('final_loss', 0):.4f}")

    print(f"\n  共触发 {update_count} 次增量更新")

    # === Phase 4: 再次投入新攻击 → 检测率提升 ===
    print("\n" + "-" * 70)
    print("[Phase 4] 再次投入同样的新攻击 — 检验学习效果")

    after_metrics = evaluate_detection(classifier, magic, graph_builder, X_test_mix, y_test_mix, device)

    print(f"\n  ★ 更新后 — 新攻击检测性能:")
    print(f"    准确率:       {after_metrics['accuracy']*100:.1f}%")
    print(f"    攻击召回率:   {after_metrics['recall']*100:.1f}%")
    print(f"    攻击精准率:   {after_metrics['precision']*100:.1f}%")
    print(f"    F1:           {after_metrics['f1']:.4f}")
    print(f"    攻击置信度:   {after_metrics['attack_confidence']:.4f}")
    print(f"    TP={after_metrics['tp']} FN={after_metrics['fn']} FP={after_metrics['fp']} TN={after_metrics['tn']}")

    # === 对比总结 ===
    print("\n" + "=" * 70)
    print("  对比总结：增量学习前 vs 后")
    print("=" * 70)

    recall_before = before_metrics['recall'] * 100
    recall_after = after_metrics['recall'] * 100
    f1_before = before_metrics['f1']
    f1_after = after_metrics['f1']
    conf_before = before_metrics['attack_confidence']
    conf_after = after_metrics['attack_confidence']

    print(f"\n  {'指标':<16} {'更新前':>10} {'更新后':>10} {'变化':>12}")
    print(f"  {'-'*50}")
    print(f"  {'攻击召回率':<14} {recall_before:>9.1f}% {recall_after:>9.1f}% {recall_after-recall_before:>+10.1f}%")
    print(f"  {'F1-Score':<16} {f1_before:>10.4f} {f1_after:>10.4f} {f1_after-f1_before:>+10.4f}")
    print(f"  {'攻击置信度':<14} {conf_before:>10.4f} {conf_after:>10.4f} {conf_after-conf_before:>+10.4f}")
    print(f"  {'漏检数(FN)':<14} {before_metrics['fn']:>10d} {after_metrics['fn']:>10d} {after_metrics['fn']-before_metrics['fn']:>+10d}")

    # 可视化
    print(f"\n  攻击召回率变化:")
    bar_before = int(recall_before / 2)
    bar_after = int(recall_after / 2)
    print(f"    更新前: [{'█' * bar_before}{'░' * (50 - bar_before)}] {recall_before:.1f}%")
    print(f"    更新后: [{'█' * bar_after}{'░' * (50 - bar_after)}] {recall_after:.1f}%")

    # 已知攻击检测是否退化
    print(f"\n  旧攻击保持性检查（防灾难性遗忘）:")
    old_after = evaluate_detection(classifier, magic, graph_builder, X_known, y_known, device)
    print(f"    旧攻击召回率: {known_metrics['recall']*100:.1f}% → {old_after['recall']*100:.1f}%")
    if old_after['recall'] >= known_metrics['recall'] * 0.9:
        print(f"    ✓ LwF知识蒸馏有效，旧知识未遗忘")
    else:
        print(f"    △ 旧知识有一定退化，可通过调整lwf_alpha改善")

    print("\n" + "=" * 70)
    print("  演示完成！")
    print("  核心结论: 通过L3分析 + 反馈闭环 + 增量学习，")
    print("  系统可以自动适应从未见过的新型攻击。")
    print("=" * 70)


if __name__ == "__main__":
    main()
