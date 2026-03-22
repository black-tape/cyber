"""CyberShield 全自动演示 Web UI

核心改进：
  - 一键「发起攻击」→ 系统全自动流转（检测→发现漏检→增量学习→重新检测）
  - 每张图表都有中文标题和解读文字
  - 实时日志逐行滚动，像真正的安全运营中心
"""

import sys
sys.path.insert(0, ".")

import time
import logging
import threading

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from torch_geometric.loader import DataLoader

from src.models.magic.model import MAGIC
from src.models.magic.trainer import MAGICTrainer
from src.models.classifier import ClassifierHead
from src.modules.incremental.module import IncrementalUpdater
from src.data.graph_builder import FlowGraphBuilder

logging.basicConfig(level=logging.WARNING)

DARK = "#0a0e17"
CARD = "#111827"
GRID = "#1e293b"
CYAN = "#06b6d4"
GREEN = "#10b981"
RED = "#ef4444"
PURPLE = "#a855f7"
AMBER = "#f59e0b"
FONT = dict(color="#94a3b8", family="monospace", size=12)


# ================================================================
# 引擎
# ================================================================

def load_kdd99():
    """加载 KDD Cup 99 真实入侵检测数据集

    来源: DARPA 资助的 MIT Lincoln Lab 网络入侵检测评估项目
    sklearn 内置，自动下载缓存，无需手动操作。
    包含 41 维网络流量特征，11 种攻击类型。
    """
    from sklearn.datasets import fetch_kddcup99
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    data = fetch_kddcup99(subset='SA', percent10=True, as_frame=True)
    df = data.frame

    # 标签: normal. → 0, 其他 → 1
    labels_raw = df.iloc[:, -1].astype(str)
    y = (labels_raw != "b'normal.'").astype(np.int64).values

    # 攻击类型名称（用于展示）
    attack_names = labels_raw[y == 1].unique().tolist()

    # 特征: 只取数值列，标准化
    X_raw = df.iloc[:, :-1]
    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns
    X = X_raw[numeric_cols].values.astype(np.float32)

    # 标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    # 限制到50维（补零或截断）
    if X.shape[1] > 50:
        X = X[:, :50]
    elif X.shape[1] < 50:
        X = np.hstack([X, np.zeros((len(X), 50 - X.shape[1]), dtype=np.float32)])

    return X, y, attack_names, labels_raw.values


class Engine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.magic = None
        self.classifier = None
        self.updater = None
        self.gb = FlowGraphBuilder(node_features=16)
        self.ready = False
        self.dataset_info = ""

    def train_baseline(self, known_attacks=None):
        """用 KDD Cup 99 真实数据训练基线

        known_attacks: 基线只用这些攻击类型训练，其余留作"新攻击"测试
        """
        X_all, y_all, atk_names, labels_raw = load_kdd99()
        self.X_all, self.y_all, self.labels_raw = X_all, y_all, labels_raw
        self.atk_names = atk_names

        if known_attacks is None:
            # 默认: 用 smurf + neptune 作为已知攻击（最常见的两种）
            known_attacks = ["b'smurf.'", "b'neptune.'"]

        # 划分: 正常 + 已知攻击 → 训练集，其余攻击 → 新攻击
        normal_mask = labels_raw == "b'normal.'"
        known_mask = np.isin(labels_raw, known_attacks)
        novel_mask = (y_all == 1) & (~known_mask)

        # 训练集: 采样正常500 + 已知攻击200
        normal_idx = np.where(normal_mask)[0]
        known_idx = np.where(known_mask)[0]
        self.novel_idx = np.where(novel_mask)[0]

        np.random.seed(42)
        n_normal = min(500, len(normal_idx))
        n_known = min(200, len(known_idx))
        sel_normal = np.random.choice(normal_idx, n_normal, replace=False)
        sel_known = np.random.choice(known_idx, n_known, replace=False) if len(known_idx) > 0 else np.array([], dtype=int)

        train_idx = np.concatenate([sel_normal, sel_known])
        np.random.shuffle(train_idx)
        X = X_all[train_idx]
        y = y_all[train_idx]
        self.train_X, self.train_y = X, y

        known_types = ", ".join(known_attacks)
        novel_types = [str(a) for a in atk_names if a not in known_attacks]
        self.dataset_info = (
            f"数据集: KDD Cup 99 (DARPA/MIT Lincoln Lab)\n"
            f"总样本: {len(X_all)} 条真实网络流量\n"
            f"正常: {normal_mask.sum()}, 攻击: {y_all.sum()} ({len(atk_names)}种)\n"
            f"基线训练用: 正常{n_normal} + 已知攻击{n_known} ({known_types})\n"
            f"留作新攻击: {len(self.novel_idx)}条 ({', '.join(novel_types[:5])})"
        )

        self.magic = MAGIC(in_dim=16, hidden_dim=64, latent_dim=64, num_layers=2).to(self.device)
        graphs = [self.gb._build_from_similarity(X[i:i+100], y[i:i+100]) for i in range(0, len(X), 100)]
        trainer = MAGICTrainer(self.magic, lr=0.001)
        loader = DataLoader(graphs, batch_size=4, shuffle=True)
        for _ in range(15): trainer.train_epoch(loader)

        self.classifier = ClassifierHead(latent_dim=64, hidden_dim=32).to(self.device)
        emb = self._embed(X, y)
        e_t = torch.tensor(emb, dtype=torch.float32).to(self.device)
        y_t = torch.tensor(y, dtype=torch.long).to(self.device)
        opt = torch.optim.Adam(self.classifier.parameters(), lr=0.001)
        self.classifier.train()
        for _ in range(40):
            opt.zero_grad(); F.cross_entropy(self.classifier(e_t), y_t).backward(); opt.step()

        self.updater = IncrementalUpdater(model=self.classifier, lr=0.001, lwf_alpha=0.5,
                                          replay_size=500, device=str(self.device))
        self.updater.replay_buffer.add(emb, y)
        self.ready = True

    def detect(self, X, y):
        self.magic.eval(); self.classifier.eval()
        g = self.gb._build_from_similarity(X.astype(np.float32), y.astype(np.int64)).to(self.device)
        with torch.no_grad():
            scores = self.magic.anomaly_score(g).cpu().numpy()
            emb = self.magic.get_embeddings(g)
            probs = F.softmax(self.classifier(emb), dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1)
        tp = int(((preds==1)&(y==1)).sum()); fn = int(((preds==0)&(y==1)).sum())
        fp = int(((preds==1)&(y==0)).sum()); tn = int(((preds==0)&(y==0)).sum())
        rec = tp/(tp+fn) if tp+fn>0 else 0; pre = tp/(tp+fp) if tp+fp>0 else 0
        f1 = 2*pre*rec/(pre+rec) if pre+rec>0 else 0
        return {"scores": scores, "probs": probs, "preds": preds, "emb": emb.cpu().numpy(),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": rec, "precision": pre, "f1": f1}

    def update(self, X, y, epochs=10):
        emb = self._embed(X, y)
        return self.updater.update(emb, y, epochs=epochs)

    def _embed(self, X, y):
        self.magic.eval()
        g = self.gb._build_from_similarity(X.astype(np.float32), y.astype(np.int64)).to(self.device)
        with torch.no_grad(): return self.magic.get_embeddings(g).cpu().numpy()

E = Engine()

ATTACKS = {
    "横向移动 (Lateral Movement)": {"mean": 0.8, "std": 2.5},
    "C2心跳 (Command & Control)": {"mean": 0.3, "std": 0.1},
    "数据窃取 (Data Exfiltration)": {"mean": 1.5, "std": 3.0},
    "暴力破解 (Brute Force)": {"mean": 2.0, "std": 0.8},
    "自定义攻击": {"mean": 1.0, "std": 1.5},
}

def gen_attack(name, n, c_mean, c_std):
    np.random.seed(int(time.time()) % 100000)
    if name == "自定义攻击":
        m, s = float(c_mean), float(c_std)
    else:
        t = ATTACKS[name]; m, s = t["mean"], t["std"]
    X = np.random.randn(int(n), 50).astype(np.float32) * s + m
    if "横向" in name:
        for i in range(len(X)):
            t = np.linspace(0, 4*np.pi, 10)
            X[i,:10] = np.sin(t + np.random.randn()*0.3) * s
        mask = np.random.rand(len(X), 15) > 0.85
        X[:, 15:30] = mask * np.random.randn(len(X), 15) * m * 3
    elif "C2" in name:
        for i in range(len(X)):
            t = np.linspace(0, 2*np.pi*5, 50)
            X[i] += np.sin(t) * 0.05
    elif "窃取" in name:
        idx = np.random.choice(len(X), len(X)//5, replace=False)
        X[idx] *= 5.0
    return X


# ================================================================
# 图表 — 每张都带中文解读
# ================================================================

def fig_anomaly_scores(scores_n, scores_a):
    """异常分数分布: 正常流量 vs 攻击流量，重叠越多说明越难分"""
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=scores_n, name="正常流量", marker_color=GREEN, opacity=0.7, nbinsx=25))
    fig.add_trace(go.Histogram(x=scores_a, name="攻击流量", marker_color=RED, opacity=0.7, nbinsx=25))
    fig.update_layout(
        barmode="overlay", plot_bgcolor=DARK, paper_bgcolor=CARD, font=FONT,
        title=dict(text="MAGIC 异常分数分布<br><sub>两条分布分开 = 模型能区分 · 重叠 = 难以区分</sub>",
                   font=dict(color=CYAN, size=14)),
        xaxis=dict(title="异常分数 (越高越可疑)", gridcolor=GRID),
        yaxis=dict(title="样本数量", gridcolor=GRID),
        height=320, margin=dict(t=60, b=40),
    )
    return fig


def fig_gauges(m, title, subtitle=""):
    """三个仪表盘: 召回率/精准率/F1"""
    fig = make_subplots(rows=1, cols=3, specs=[[{"type":"indicator"}]*3])
    items = [
        (m["recall"]*100, "召回率\n(漏了多少攻击)", RED),
        (m["precision"]*100, "精准率\n(误报多不多)", AMBER),
        (m["f1"]*100, "F1综合分\n(越高越好)", GREEN),
    ]
    for i, (v, name, c) in enumerate(items):
        fig.add_trace(go.Indicator(
            mode="gauge+number", value=v,
            title=dict(text=name, font=dict(size=11, color="#94a3b8")),
            number=dict(suffix="%", font=dict(size=20, color=c)),
            gauge=dict(axis=dict(range=[0,100], tickcolor="#333"),
                       bar=dict(color=c), bgcolor="#1e293b", bordercolor="#334155",
                       steps=[dict(range=[0,30],color="#1c1917"),
                              dict(range=[30,70],color="#1c1c17"),
                              dict(range=[70,100],color="#171c17")]),
        ), row=1, col=i+1)
    fig.update_layout(paper_bgcolor=CARD, height=200, margin=dict(l=15,r=15,t=50,b=10),
                      title=dict(text=f"{title}<br><sub>{subtitle}</sub>",
                                 font=dict(color=CYAN, size=13)))
    return fig


def fig_comparison(bm, am):
    """前后对比柱状图"""
    names = ["召回率\n(检出攻击)", "精准率\n(减少误报)", "F1\n(综合)"]
    bv = [bm["recall"]*100, bm["precision"]*100, bm["f1"]*100]
    av = [am["recall"]*100, am["precision"]*100, am["f1"]*100]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="学习前", x=names, y=bv, marker_color=RED, opacity=0.7,
                         text=[f"{v:.0f}%" for v in bv], textposition="outside",
                         textfont=dict(color=RED, size=14)))
    fig.add_trace(go.Bar(name="学习后", x=names, y=av, marker_color=GREEN, opacity=0.9,
                         text=[f"{v:.0f}%" for v in av], textposition="outside",
                         textfont=dict(color=GREEN, size=14)))
    fig.update_layout(
        barmode="group", plot_bgcolor=DARK, paper_bgcolor=CARD, font=FONT,
        title=dict(text="增量学习效果对比<br><sub>绿色柱子比红色高 = 学习有效</sub>",
                   font=dict(color=PURPLE, size=14)),
        yaxis=dict(range=[0,115], gridcolor=GRID),
        height=350, margin=dict(t=60),
    )
    return fig


def fig_confusion(m, title):
    """混淆矩阵: 4个格子的含义"""
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    text = [[f"正确放行\n{m['tn']}", f"误报(冤枉)\n{m['fp']}"],
            [f"漏报(危险!)\n{m['fn']}", f"正确拦截\n{m['tp']}"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["模型判: 正常","模型判: 攻击"], y=["真实: 正常","真实: 攻击"],
        text=text, texttemplate="%{text}", textfont=dict(size=14, color="white"),
        colorscale=[[0,DARK],[0.5,"#1e3a5f"],[1,RED]], showscale=False,
    ))
    fig.update_layout(
        plot_bgcolor=DARK, paper_bgcolor=CARD, font=FONT,
        title=dict(text=f"{title}<br><sub>左下角(漏报)越少越好 · 右上角(误报)越少越好</sub>",
                   font=dict(color=CYAN, size=13)),
        height=270, margin=dict(t=60, b=30),
    )
    return fig


def fig_tsne(emb, labels, title):
    """嵌入空间散点图"""
    from sklearn.manifold import TSNE
    n = min(len(emb), 400)
    idx = np.random.choice(len(emb), n, replace=False)
    emb_s, lab_s = emb[idx], labels[idx]
    coords = TSNE(n_components=2, random_state=42, perplexity=min(25, n-1)).fit_transform(emb_s)

    fig = go.Figure()
    m0, m1 = lab_s==0, lab_s==1
    fig.add_trace(go.Scatter(x=coords[m0,0], y=coords[m0,1], mode="markers", name="正常",
                             marker=dict(color=GREEN, size=5, opacity=0.6)))
    fig.add_trace(go.Scatter(x=coords[m1,0], y=coords[m1,1], mode="markers", name="攻击",
                             marker=dict(color=RED, size=5, opacity=0.6)))
    fig.update_layout(
        plot_bgcolor=DARK, paper_bgcolor=CARD, font=FONT,
        title=dict(text=f"{title}<br><sub>两团分得越开 = 模型区分能力越强</sub>",
                   font=dict(color=CYAN, size=13)),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
        height=320, margin=dict(t=60),
    )
    return fig


def fig_loss(losses):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=losses, mode="lines+markers+text",
                             line=dict(color=PURPLE, width=2),
                             marker=dict(color=PURPLE, size=8),
                             text=[f"{l:.2f}" for l in losses], textposition="top center",
                             textfont=dict(color=PURPLE, size=11),
                             fill="tozeroy", fillcolor="rgba(168,85,247,0.1)"))
    fig.update_layout(
        plot_bgcolor=DARK, paper_bgcolor=CARD, font=FONT,
        title=dict(text="增量更新 Loss 下降曲线<br><sub>持续下降 = 模型在学会新攻击</sub>",
                   font=dict(color=PURPLE, size=13)),
        xaxis=dict(title="更新批次", gridcolor=GRID),
        yaxis=dict(title="Loss (越低越好)", gridcolor=GRID),
        height=260, margin=dict(t=60, b=40),
    )
    return fig


# ================================================================
# 核心回调: 全自动流转
# ================================================================

def auto_pipeline(attack_name, n_samples, c_mean, c_std, progress=gr.Progress()):
    """一键触发全自动流程:
    基线训练 → 生成攻击 → 首次检测(失败) → 增量学习 → 重新检测(成功) → 旧攻击验证
    """
    log_lines = []
    def log(msg):
        log_lines.append(msg)
        return "\n".join(log_lines)

    # ===== Phase 1: 基线训练 =====
    progress(0.02, desc="[1/6] 训练基线模型...")
    log_text = log("━━━━━ Phase 1: 训练基线模型 ━━━━━")
    log_text = log(f"设备: {E.device}")
    log_text = log("训练数据: 正常流量500条 + 已知DDoS攻击200条")
    yield log_text, None, None, None, None, None, None, None

    E.train_baseline()
    base_m = E.detect(E.train_X, E.train_y)
    log_text = log(f"✓ MAGIC (图神经网络) 训练完成")
    log_text = log(f"✓ ClassifierHead (分类器) 训练完成")
    log_text = log(f"  已知攻击召回率: {base_m['recall']*100:.0f}%")
    log_text = log("")
    progress(0.15)
    yield log_text, None, None, None, None, None, None, None

    # ===== Phase 2: 生成新攻击 =====
    progress(0.18, desc="[2/6] 生成新型攻击流量...")
    log_text = log("━━━━━ Phase 2: 新型攻击来袭 ━━━━━")
    log_text = log(f"攻击类型: {attack_name}")
    n = int(n_samples)
    X_atk = gen_attack(attack_name, n, c_mean, c_std)
    y_atk = np.ones(n, dtype=np.int64)
    np.random.seed(77)
    X_nor = np.random.randn(300, 50).astype(np.float32) * 0.5
    y_nor = np.zeros(300, dtype=np.int64)
    X_mix = np.vstack([X_nor, X_atk]).astype(np.float32)
    y_mix = np.concatenate([y_nor, y_atk])
    log_text = log(f"测试集: 正常300条 + 新攻击{n}条")
    log_text = log(f"⚠ 这种攻击模型从未见过！")
    log_text = log("")
    yield log_text, None, None, None, None, None, None, None

    # ===== Phase 3: 首次检测 =====
    progress(0.25, desc="[3/6] MAGIC 首次检测 (预期失败)...")
    log_text = log("━━━━━ Phase 3: 首次检测 ━━━━━")
    before = E.detect(X_mix, y_mix)
    log_text = log(f"MAGIC 异常检测... 完成")
    log_text = log(f"ClassifierHead 分类... 完成")
    log_text = log(f"")
    log_text = log(f"★ 检测结果:")
    log_text = log(f"  攻击召回率: {before['recall']*100:.1f}%  {'← 严重漏检!' if before['recall']<0.5 else ''}")
    log_text = log(f"  漏报数量:   {before['fn']}个攻击未被发现")
    log_text = log(f"  正确拦截:   {before['tp']}个")
    log_text = log(f"")
    if before['recall'] < 0.5:
        log_text = log(f"⛔ 系统判定: 检测能力不足，启动增量学习!")
    else:
        log_text = log(f"△ 检测有一定效果，但仍需增量学习提升")
    log_text = log("")
    progress(0.35)

    g1 = fig_gauges(before, "首次检测 — 更新前", "模型从未见过这种攻击")
    s1 = fig_anomaly_scores(before["scores"][y_mix==0], before["scores"][y_mix==1])
    c1 = fig_confusion(before, "首次检测混淆矩阵")
    t1 = fig_tsne(before["emb"], y_mix, "嵌入空间 — 更新前")
    yield log_text, g1, s1, c1, t1, None, None, None

    # ===== Phase 4: 增量学习 =====
    progress(0.40, desc="[4/6] 增量学习 (LwF真实梯度更新)...")
    log_text = log("━━━━━ Phase 4: 增量学习 ━━━━━")
    log_text = log("使用 LwF (Learning without Forgetting) 算法")
    log_text = log("经验回放缓冲区保护旧知识不被遗忘")
    log_text = log("")

    losses = []
    batch = 80
    for i in range(0, len(X_atk), batch):
        bx = X_atk[i:i+batch]; by = y_atk[i:i+batch]
        stats = E.update(bx, by, epochs=10)
        losses.append(stats["final_loss"])
        log_text = log(f"  更新 batch {len(losses)}: loss={stats['final_loss']:.3f} ({len(bx)}个新样本)")
        progress(0.40 + 0.25 * (i+batch)/len(X_atk))
        yield log_text, g1, s1, c1, t1, None, None, None

    # 补充正常样本防偏移
    stats = E.update(X_nor[:80], y_nor[:80], epochs=5)
    losses.append(stats["final_loss"])
    log_text = log(f"  平衡更新: loss={stats['final_loss']:.3f} (80个正常样本防偏移)")
    log_text = log(f"")
    log_text = log(f"✓ 共 {len(losses)} 次梯度更新完成")
    log_text = log("")

    l_fig = fig_loss(losses)
    yield log_text, g1, s1, c1, t1, None, l_fig, None

    # ===== Phase 5: 重新检测 =====
    progress(0.72, desc="[5/6] 重新检测 — 验证学习效果...")
    log_text = log("━━━━━ Phase 5: 重新检测 ━━━━━")
    log_text = log("用更新后的模型重新检测相同的攻击流量...")

    after = E.detect(X_mix, y_mix)
    dr = (after["recall"] - before["recall"]) * 100

    log_text = log(f"")
    log_text = log(f"★ 学习效果:")
    log_text = log(f"  召回率: {before['recall']*100:.1f}% → {after['recall']*100:.1f}%  ({dr:+.1f}%)")
    log_text = log(f"  F1:    {before['f1']:.3f} → {after['f1']:.3f}  ({after['f1']-before['f1']:+.3f})")
    log_text = log(f"  漏报:  {before['fn']} → {after['fn']}  (减少{before['fn']-after['fn']}个)")
    log_text = log("")

    g2 = fig_gauges(after, "重新检测 — 更新后", f"召回率提升 {dr:+.1f}%")
    cmp = fig_comparison(before, after)
    c2 = fig_confusion(after, "更新后混淆矩阵")
    t2 = fig_tsne(after["emb"], y_mix, "嵌入空间 — 更新后")
    progress(0.85)
    yield log_text, g2, s1, c2, t2, cmp, l_fig, None

    # ===== Phase 6: 旧攻击验证 =====
    progress(0.90, desc="[6/6] 验证旧攻击知识保持...")
    log_text = log("━━━━━ Phase 6: 旧攻击知识验证 ━━━━━")
    old_m = E.detect(E.train_X, E.train_y)
    log_text = log(f"  旧攻击(DDoS)召回率: {old_m['recall']*100:.1f}%")
    if old_m["recall"] > 0.85:
        log_text = log(f"  ✓ LwF知识蒸馏有效 — 旧知识完整保留!")
    else:
        log_text = log(f"  △ 旧知识有一定退化，可调整 lwf_alpha 改善")
    log_text = log("")
    log_text = log("━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    log_text = log("全自动流程完成")
    log_text = log(f"结论: 面对从未见过的 [{attack_name}]，")
    log_text = log(f"系统通过增量学习，召回率从 {before['recall']*100:.0f}% 提升到 {after['recall']*100:.0f}%")
    log_text = log(f"同时旧攻击知识保持 {old_m['recall']*100:.0f}%")

    progress(1.0)
    yield log_text, g2, s1, c2, t2, cmp, l_fig, None


# ================================================================
# CSS
# ================================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=JetBrains+Mono:wght@400;500&display=swap');
.gradio-container {
    background: linear-gradient(180deg, #0a0e17 0%, #111827 100%) !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.title-bar {
    text-align: center; padding: 15px 0 5px;
    background: linear-gradient(90deg, #06b6d4, #a855f7, #ef4444);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 2em; font-weight: 700; letter-spacing: 4px;
}
.sub-bar { text-align:center; color:#64748b; font-size:0.85em; margin-bottom:10px; }
.section-label {
    color: #06b6d4; font-family: 'Orbitron', sans-serif;
    font-size: 0.95em; letter-spacing: 1px; padding: 8px 0 4px;
    border-bottom: 1px solid #1e293b; margin-bottom: 8px;
}
textarea, .prose {
    background: #0f172a !important; color: #10b981 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important; line-height: 1.5 !important;
    border: 1px solid #1e293b !important;
}
button.primary {
    background: linear-gradient(135deg, #06b6d4, #a855f7) !important;
    border: none !important; color: white !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 1.1em !important; letter-spacing: 2px !important;
    padding: 12px 24px !important;
}
button.primary:hover {
    box-shadow: 0 0 30px rgba(6,182,212,0.4) !important;
}
.tab-nav button { color: #64748b !important; font-family: 'Orbitron', sans-serif !important; }
.tab-nav button.selected { color: #06b6d4 !important; border-bottom-color: #06b6d4 !important; }
"""

# ================================================================
# 界面
# ================================================================

def build():
    with gr.Blocks(css=CSS, title="CyberShield", theme=gr.themes.Base()) as app:
        gr.HTML('<div class="title-bar">CYBERSHIELD</div>')
        gr.HTML('<div class="sub-bar">面向APT攻击的三层路由协同防御系统 · 全自动演示 · 每步真实计算</div>')

        with gr.Tabs():
            with gr.Tab("全自动演示"):
                gr.HTML('<div class="section-label">攻击配置 — 选择攻击类型后点击按钮，系统全自动流转</div>')
                with gr.Row():
                    atk = gr.Dropdown(list(ATTACKS.keys()), value="横向移动 (Lateral Movement)", label="攻击类型")
                    ns = gr.Slider(50, 500, 200, step=50, label="攻击样本数")
                    cm = gr.Number(1.0, label="自定义均值")
                    cs = gr.Number(1.5, label="自定义标准差")

                btn = gr.Button("发起攻击 → 全自动检测+学习+验证", variant="primary")

                gr.HTML('<div class="section-label">实时日志</div>')
                log = gr.Textbox(lines=22, interactive=False, show_label=False,
                                 value="等待发起攻击...\n\n"
                                       "点击上方按钮，系统将自动执行:\n"
                                       "  ① 训练基线模型 (MAGIC + 分类器)\n"
                                       "  ② 生成新型攻击流量\n"
                                       "  ③ 首次检测 (预期失败 — 模型没见过)\n"
                                       "  ④ 增量学习 (LwF 真实梯度更新)\n"
                                       "  ⑤ 重新检测 (验证学习效果)\n"
                                       "  ⑥ 旧攻击验证 (确认知识未遗忘)")

                gr.HTML('<div class="section-label">检测性能仪表盘</div>')
                gauge = gr.Plot()

                gr.HTML('<div class="section-label">详细分析图表</div>')
                with gr.Row():
                    score_plot = gr.Plot()
                    tsne_plot = gr.Plot()
                with gr.Row():
                    cm_plot = gr.Plot()
                    compare_plot = gr.Plot()
                with gr.Row():
                    loss_plot = gr.Plot()
                    extra_plot = gr.Plot()

                btn.click(
                    auto_pipeline,
                    inputs=[atk, ns, cm, cs],
                    outputs=[log, gauge, score_plot, cm_plot, tsne_plot, compare_plot, loss_plot, extra_plot],
                )

            with gr.Tab("上传CSV测试"):
                gr.HTML('<div class="section-label">上传真实攻击流量 CSV 文件</div>')
                gr.HTML('<p style="color:#64748b">上传包含数值特征的CSV文件，系统将自动提取特征并走完整个检测→学习→再检测流程</p>')
                csv_file = gr.File(label="上传CSV", file_types=[".csv"])
                csv_btn = gr.Button("检测上传的流量", variant="primary")
                csv_log = gr.Textbox(lines=15, interactive=False, show_label=False, value="等待上传...")
                csv_gauge = gr.Plot()
                with gr.Row():
                    csv_cm = gr.Plot()
                    csv_cmp = gr.Plot()

                def csv_pipeline(file, progress=gr.Progress()):
                    if file is None:
                        return "请先上传CSV文件", None, None, None
                    import pandas as pd
                    try:
                        df = pd.read_csv(file.name)
                    except Exception as e:
                        return f"读取失败: {e}", None, None, None

                    numeric = df.select_dtypes(include=[np.number])
                    if len(numeric.columns) == 0:
                        return "CSV中没有数值列", None, None, None

                    X = numeric.values.astype(np.float32)
                    if X.shape[1] > 50: X = X[:, :50]
                    elif X.shape[1] < 50:
                        X = np.hstack([X, np.zeros((len(X), 50-X.shape[1]), dtype=np.float32)])

                    y_atk = np.ones(len(X), dtype=np.int64)
                    np.random.seed(77)
                    X_nor = np.random.randn(min(300,len(X)), 50).astype(np.float32)*0.5
                    y_nor = np.zeros(len(X_nor), dtype=np.int64)
                    X_mix = np.vstack([X_nor, X]); y_mix = np.concatenate([y_nor, y_atk])

                    progress(0.1, desc="训练基线...")
                    if not E.ready: E.train_baseline()

                    progress(0.3, desc="首次检测...")
                    bm = E.detect(X_mix, y_mix)

                    progress(0.5, desc="增量学习...")
                    losses = []
                    for i in range(0, len(X), 80):
                        s = E.update(X[i:i+80], y_atk[i:i+80], epochs=10)
                        losses.append(s["final_loss"])
                    E.update(X_nor[:80], y_nor[:80], epochs=5)

                    progress(0.8, desc="重新检测...")
                    am = E.detect(X_mix, y_mix)

                    txt = (f"CSV: {len(df)}行 × {len(df.columns)}列\n"
                           f"提取特征: {X.shape[0]} × 50\n\n"
                           f"更新前: 召回率{bm['recall']*100:.1f}% F1={bm['f1']:.3f}\n"
                           f"更新后: 召回率{am['recall']*100:.1f}% F1={am['f1']:.3f}\n"
                           f"提升: {(am['recall']-bm['recall'])*100:+.1f}%")
                    return txt, fig_gauges(am, "CSV流量检测", "更新后"), fig_confusion(am, "混淆矩阵"), fig_comparison(bm, am)

                csv_btn.click(csv_pipeline, inputs=[csv_file],
                              outputs=[csv_log, csv_gauge, csv_cm, csv_cmp])

            with gr.Tab("系统架构"):
                gr.HTML(f"""
                <div style="color:#94a3b8; font-family:'JetBrains Mono',monospace; padding:20px;
                            background:{CARD}; border:1px solid {GRID}; border-radius:8px;">
                <h2 style="color:{CYAN}; font-family:Orbitron,sans-serif;">CyberShield v0.2.0</h2>
                <p>面向境外APT攻击的小Agent+大模型协同防御系统</p>
                <hr style="border-color:{GRID}">
                <h3 style="color:{GREEN}">三层路由架构</h3>
                <pre style="color:{GREEN}; line-height:1.8">
  流量输入
    ↓
  L1 快速分诊 (百炼Qwen-turbo, ~毫秒)
    ├── 置信度 > 0.85 → 直接决策 (70-80%流量在这里解决)
    ↓ 不确定
  L2 神经网络 (GNN+LSTM+AE, ~毫秒)
    ├── 策略熵 < 0.3 → 决策输出 (10-20%流量)
    ↓ 仍不确定
  L3 深度分析 (Claude/Qwen-max, ~秒)
    ├── 生成检测规则
    ↓
  反馈闭环
    └── 累积规则 → 增量学习 → L2模型变强 → 下次更多流量在L1/L2解决
                </pre>
                <hr style="border-color:{GRID}">
                <h3 style="color:{AMBER}">核心技术</h3>
                <table style="color:#94a3b8; width:100%; border-collapse:collapse;">
                <tr><td style="color:{GREEN};padding:6px">MAGIC</td>
                    <td>自监督图神经网络异常检测 — 不需要标签就能学习正常模式</td></tr>
                <tr><td style="color:{AMBER};padding:6px">DeepStageAgent</td>
                    <td>GNN+LSTM+AutoEncoder 多模态感知 + PPO强化学习决策</td></tr>
                <tr><td style="color:{RED};padding:6px">LLMAnalyzer</td>
                    <td>Claude/Qwen 大模型深度APT分析 + 自动规则生成</td></tr>
                <tr><td style="color:{PURPLE};padding:6px">IncrementalUpdater</td>
                    <td>LwF知识蒸馏 + 经验回放 — 学新不忘旧</td></tr>
                </table>
                <hr style="border-color:{GRID}">
                <h3 style="color:{PURPLE}">增量学习原理</h3>
                <p><b style="color:{PURPLE}">LwF (Learning without Forgetting)</b>: 在学习新攻击时，
                用旧模型的输出作为"软标签"做知识蒸馏，同时从经验回放缓冲区采样旧数据混合训练。
                这样新攻击检测率提升的同时，旧攻击的检测能力不会退化。</p>
                </div>
                """)

    return app


if __name__ == "__main__":
    app = build()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
