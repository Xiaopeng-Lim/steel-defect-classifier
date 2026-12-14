"""生成报告所需示意图：系统流程图、网络结构图、类别分布图、数据增强效果图。

用法:
    python src/make_figures.py --out-dir report/figures
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from model import CLASSES, CLASS_NAMES_CN, build_transforms

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

BLUE = "#1f4e79"
BLUE_L = "#eaf1f8"
ORANGE = "#c9761c"
ORANGE_L = "#fdf3e6"
GREY = "#5b6b7b"


def box(ax, x, y, w, h, text, fc=BLUE_L, ec=BLUE, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.1, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color="#16202b", wrap=True,
            fontweight="bold" if bold else "normal")


def arrow(ax, xy1, xy2, color=GREY, style="-|>", lw=1.1, ls="-"):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle=style, mutation_scale=11,
                                 linewidth=lw, color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def fig_flowchart(out: Path):
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")

    ax.text(0.15, 4.9, "离线训练链路", fontsize=10, color=BLUE, fontweight="bold")
    ax.text(0.15, 2.05, "在线推理链路", fontsize=10, color=ORANGE, fontweight="bold")
    ax.plot([0.15, 9.85], [2.35, 2.35], color="#dfe6ee", lw=1, ls="--")

    w, h = 1.62, 0.78
    top = [
        ("NEU-DET 原始图像\n6 类 × 300 张", BLUE_L, BLUE),
        ("数据整理\nMD5 去重 + 分层划分\n7:1.5:1.5", BLUE_L, BLUE),
        ("预处理\n随机裁剪/翻转/旋转\n归一化", BLUE_L, BLUE),
        ("模型训练\nResNet18 + CBAM\nAdamW + 余弦退火", ORANGE_L, ORANGE),
        ("过程监控\nTensorBoard\nruns/ 三组实验", BLUE_L, BLUE),
        ("模型评估\n指标 / 混淆矩阵\n错误案例", BLUE_L, BLUE),
    ]
    xs = [0.2, 2.02, 3.84, 5.66, 7.48]
    for i, (text, fc, ec) in enumerate(top):
        row = 0 if i < 5 else 1
        x = xs[i] if i < 5 else 0.2
        y = 3.62 if row == 0 else 2.62
        box(ax, x, y, w, h, text, fc=fc, ec=ec)
        if i and i < 5:
            arrow(ax, (xs[i - 1] + w, y + h / 2), (x, y + h / 2))
        if i == 5:
            arrow(ax, (xs[4] + w / 2, 3.62), (x + w / 2, 2.62 + h))

    box(ax, 2.02, 2.62, 1.62, 0.78, "最佳权重\nmodels/best_model.pth", fc=BLUE_L, ec=BLUE)
    arrow(ax, (0.2 + w, 2.62 + h / 2), (2.02, 2.62 + h / 2))

    box(ax, 3.84, 2.62, 1.62, 0.78, "Flask 服务\n/model-info /health\n/predict", fc=ORANGE_L, ec=ORANGE)
    arrow(ax, (3.64, 3.01), (3.84, 3.01))

    box(ax, 5.66, 2.62, 1.62, 0.78, "前端页面\n上传 + 预览\nTop-3 + 耗时", fc=ORANGE_L, ec=ORANGE)
    arrow(ax, (5.46, 3.01), (5.66, 3.01))

    box(ax, 7.48, 2.62, 1.62, 0.78, "质检辅助结论\n类别 + 置信度\n人工复核", fc=ORANGE_L, ec=ORANGE)
    arrow(ax, (7.28, 3.01), (7.48, 3.01))

    box(ax, 0.2, 0.55, 8.9, 1.1,
        "数据一致性约束：训练 / 评估 / 前端推理共用 model.py 中的 build_transforms，"
        "输入统一为 3×160×160 与 ImageNet 均值方差；页面结果只能由 best_model.pth 实时推理产生，"
        "不在脚本中写死任何类别或置信度。",
        fc="#f7f9fb", ec="#c8d4e0", fs=8.5)
    fig.tight_layout()
    fig.savefig(out / "fig_flowchart.png")
    plt.close(fig)


def fig_architecture(out: Path):
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")

    stages = [
        ("输入\n3×160×160", 1.05, BLUE_L, BLUE),
        ("Conv 7×7/2\n64 通道\n+MaxPool", 0.95, BLUE_L, BLUE),
        ("layer1\n2×BasicBlock\n64 通道", 1.15, ORANGE_L, ORANGE),
        ("layer2\n2×BasicBlock\n128 通道", 1.2, ORANGE_L, ORANGE),
        ("layer3\n2×BasicBlock\n256 通道", 1.2, ORANGE_L, ORANGE),
        ("layer4\n2×BasicBlock\n512 通道", 1.2, ORANGE_L, ORANGE),
        ("GAP\n→512", 0.75, BLUE_L, BLUE),
        ("Dropout 0.4\nFC 512→6", 1.05, BLUE_L, BLUE),
        ("Softmax\n6 类概率", 0.95, BLUE_L, BLUE),
    ]
    x = 0.12
    centers = []
    for text, w, fc, ec in stages:
        box(ax, x, 1.55, w, 1.05, text, fc=fc, ec=ec, fs=7.6)
        centers.append((x, w))
        x += w + 0.16
    for i in range(len(centers) - 1):
        x1 = centers[i][0] + centers[i][1]
        arrow(ax, (x1 + 0.005, 2.08), (centers[i + 1][0] - 0.005, 2.08))

    ax.text(0.12, 1.05, "▎CBAM 单元：通道注意力(平均池化 + 最大池化 → 共享 MLP → Sigmoid 加权)"
                        " → 空间注意力(通道维平均/最大拼接 → 7×7 卷积 → Sigmoid 加权)",
            fontsize=8, color=ORANGE)
    ax.text(0.12, 0.62, "▎注意力插入位置：每个 BasicBlock 的第二个 BN 之后、残差相加之前；"
                        "共 16 个 CBAM 单元，新增参数量约 0.09 M。",
            fontsize=8, color=GREY)
    ax.text(0.12, 0.28, f"▎输出类别顺序：{'、'.join(CLASS_NAMES_CN[c] for c in CLASSES)}",
            fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(out / "fig_architecture.png")
    plt.close(fig)


def fig_class_dist(out: Path, data_root: Path):
    stats = json.loads((data_root / "statistics.json").read_text(encoding="utf-8"))
    classes = CLASSES
    train = [stats["per_class"][c]["train"] for c in classes]
    val = [stats["per_class"][c]["val"] for c in classes]
    test = [stats["per_class"][c]["test"] for c in classes]

    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=200)
    idx = np.arange(len(classes))
    w = 0.26
    ax.bar(idx - w, train, w, label="训练集", color=BLUE)
    ax.bar(idx, val, w, label="验证集", color=ORANGE)
    ax.bar(idx + w, test, w, label="测试集", color="#6a8fa8")
    for i in range(len(classes)):
        ax.text(idx[i] - w, train[i] + 3, str(train[i]), ha="center", fontsize=7.5, color=BLUE)
        ax.text(idx[i], val[i] + 3, str(val[i]), ha="center", fontsize=7.5, color=ORANGE)
        ax.text(idx[i] + w, test[i] + 3, str(test[i]), ha="center", fontsize=7.5, color="#6a8fa8")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"{CLASS_NAMES_CN[c]}\n{c}" for c in classes], fontsize=8.5)
    ax.set_ylabel("图片数量")
    ax.set_ylim(0, max(train) * 1.25)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)
    ax.set_title(f"六类样本数量与独立划分（总计 {stats['total']} 张，"
                 f"MD5 去重 {stats['md5_duplicates_removed']} 张）",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_class_distribution.png")
    plt.close(fig)


def fig_augmentation(out: Path, data_root: Path):
    src = sorted((data_root / "train" / "scratches").glob("*.jpg"))
    if not src:
        return
    img = Image.open(src[0]).convert("RGB")
    train_tf = build_transforms(160, train=True)

    fig, axes = plt.subplots(1, 5, figsize=(11, 2.7), dpi=200)
    axes[0].imshow(img.resize((160, 160)))
    axes[0].set_title("原图", fontsize=9)
    axes[0].axis("off")
    random.seed(0)
    for i in range(1, 5):
        tensor = train_tf(img)
        vis = tensor.permute(1, 2, 0).numpy()
        vis = vis * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        axes[i].imshow(np.clip(vis, 0, 1))
        axes[i].set_title(f"增强样本 {i}", fontsize=9)
        axes[i].axis("off")
    fig.suptitle("训练阶段随机增强效果（裁剪 / 翻转 / 旋转 / 亮度对比度扰动 + 归一化反变换显示）",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_augmentation.png")
    plt.close(fig)


def fig_samples(out: Path, data_root: Path):
    """12 张数据集样例图（每类 2 张），用于报告的“真实数据证明”一节。"""
    sample_dir = data_root / "samples"
    files = sorted(sample_dir.glob("*"))
    if not files:
        return
    cols, rows = 6, 2
    fig, axes = plt.subplots(rows, cols, figsize=(11, 4.2), dpi=200)
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, path in zip(axes, files[: cols * rows]):
        cls = path.name.split("__")[0]
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{CLASS_NAMES_CN.get(cls, cls)}\n{path.name.split('__')[1]}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_samples.png")
    plt.close(fig)


def fig_robustness(out: Path, figures_dir: Path):
    """三组实验在不同退化条件下的准确率对比。"""
    import json
    names = {
        "robustness_e1_cnn_scratch.json": "E1 自定义 CNN",
        "robustness_e2_resnet18_frozen.json": "E2 冻结主干",
        "robustness_e3_resnet18_cbam_finetune.json": "E3 CBAM 微调",
    }
    data, labels = {}, ["clean", "bright_dark", "bright_bright", "blur", "noise", "jpeg", "occlude"]
    for fname, label in names.items():
        p = figures_dir / fname
        if p.exists():
            data[label] = json.loads(p.read_text(encoding="utf-8"))
    if not data:
        return
    cn = {"clean": "原图", "bright_dark": "亮度×0.45", "bright_bright": "亮度×1.8",
          "blur": "高斯模糊", "noise": "高斯噪声", "jpeg": "JPEG-25", "occlude": "中心遮挡"}
    idx = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.2, 3.8), dpi=200)
    for i, (label, vals) in enumerate(data.items()):
        ys = [vals.get(k, 0) * 100 for k in labels]
        ax.bar(idx + (i - 1) * w, ys, w, label=label)
        for x, y in zip(idx + (i - 1) * w, ys):
            ax.text(x, y + 0.6, f"{y:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(idx)
    ax.set_xticklabels([cn[k] for k in labels], fontsize=8.5)
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=3)
    ax.set_title("成像退化条件下的鲁棒性对比", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_robustness.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="report/figures")
    ap.add_argument("--data-root", default="dataset")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_flowchart(out)
    fig_architecture(out)
    fig_class_dist(out, Path(args.data_root))
    fig_augmentation(out, Path(args.data_root))
    fig_samples(out, Path(args.data_root))
    fig_robustness(out, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
