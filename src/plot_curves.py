"""从 runs/ 的 TensorBoard 事件文件中解析曲线并绘图（报告插图用）。

用法:
    python src/plot_curves.py --runs-dir runs --out-dir report/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

TAGS = {
    "Loss/train": "训练集 Loss",
    "Loss/val": "验证集 Loss",
    "Accuracy/train": "训练集准确率",
    "Accuracy/val": "验证集准确率",
    "LearningRate": "学习率",
}


def read_scalars(log_dir: Path) -> dict:
    acc = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    data = {}
    for tag in tags:
        events = acc.Scalars(tag)
        data[tag] = ([e.step for e in events], [e.value for e in events])
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="report/figures")
    ap.add_argument("--main-exp", default="e3_resnet18_cbam_finetune")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted([p for p in Path(args.runs_dir).iterdir() if p.is_dir()])

    # 图1：主实验的 Loss / Accuracy / LR 四个子图
    main_dir = Path(args.runs_dir) / args.main_exp
    if main_dir.exists():
        d = read_scalars(main_dir)
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=200)
        pairs = [("Loss/train", "Loss/val", "Loss", axes[0, 0]),
                 ("Accuracy/train", "Accuracy/val", "准确率", axes[0, 1])]
        for tag_a, tag_b, ylabel, ax in pairs:
            if tag_a in d:
                ax.plot(d[tag_a][0], d[tag_a][1], marker="o", ms=3,
                        label=TAGS[tag_a], color="#c0392b")
            if tag_b in d:
                ax.plot(d[tag_b][0], d[tag_b][1], marker="s", ms=3,
                        label=TAGS[tag_b], color="#2c7fb8")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend()
        ax = axes[1, 0]
        if "Loss/val" in d:
            ax.plot(d["Loss/val"][0], d["Loss/val"][1], marker="s", ms=3,
                    color="#2c7fb8", label="验证集 Loss")
            best_i = min(range(len(d["Loss/val"][1])), key=lambda i: d["Loss/val"][1][i])
            bx, by = d["Loss/val"][0][best_i], d["Loss/val"][1][best_i]
            ax.annotate(f"最低点 Epoch {bx}\n{by:.4f}", xy=(bx, by),
                        xytext=(bx * 0.55, by + 0.18), fontsize=8,
                        arrowprops=dict(arrowstyle="->", color="gray"))
            ax.set_xlabel("Epoch")
            ax.set_ylabel("验证集 Loss")
            ax.grid(alpha=0.3)
            ax.legend()
        ax = axes[1, 1]
        if "LearningRate" in d:
            ax.plot(d["LearningRate"][0], d["LearningRate"][1], marker="o", ms=3,
                    color="#7b5aa6")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("学习率")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.grid(alpha=0.3)
        fig.suptitle(f"主实验训练曲线（{args.main_exp}，数据源 runs/）", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "curves_main.png")
        plt.close(fig)
        print("saved", out / "curves_main.png")

    # 图2：三组实验验证集 Loss / 准确率对比
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200)
    colors = ["#c0392b", "#e67e22", "#2c7fb8", "#16a085"]
    for i, run in enumerate(runs):
        d = read_scalars(run)
        if "Loss/val" in d:
            axes[0].plot(d["Loss/val"][0], d["Loss/val"][1], marker="o", ms=3,
                         label=run.name, color=colors[i % len(colors)])
        if "Accuracy/val" in d:
            axes[1].plot(d["Accuracy/val"][0], d["Accuracy/val"][1], marker="s", ms=3,
                         label=run.name, color=colors[i % len(colors)])
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("验证集 Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("验证集准确率")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("三组对照实验对比（数据源 runs/）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "curves_compare.png")
    plt.close(fig)
    print("saved", out / "curves_compare.png")


if __name__ == "__main__":
    main()
