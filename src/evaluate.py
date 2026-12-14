"""测试集评估：整体指标、分类报告、混淆矩阵、错误案例清单。

用法:
    python src/evaluate.py --checkpoint models/best_model.pth
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import build_loaders          # noqa: E402
from model import CLASSES, build_model        # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def load_checkpoint(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]),
                        pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def plot_confusion(cm: np.ndarray, classes, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/best_model.pth")
    ap.add_argument("--data-root", default="dataset")
    ap.add_argument("--out-dir", default="report/figures")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    img_size = ckpt["img_size"]
    print(f"[eval] checkpoint={args.checkpoint} model={ckpt['model_name']} "
          f"epoch={ckpt['epoch']} img_size={img_size} device={device}")

    _, _, test_loader = build_loaders(args.data_root, img_size, args.batch_size,
                                      args.num_workers)
    paths = [s[0] for s in test_loader.dataset.samples]
    y_true, y_pred, probs_all = [], [], []

    t0 = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            probs_all.append(probs)
            y_pred.extend(probs.argmax(1).tolist())
            y_true.extend(labels.tolist())
    elapsed = time.time() - t0
    probs_all = np.concatenate(probs_all, axis=0)

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro",
                                            zero_division=0)
    top3 = float(np.mean([t in np.argsort(-p)[:3] for t, p in zip(y_true, probs_all)]))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    plot_confusion(cm, CLASSES, out_dir / "confusion_matrix.png",
                   f"测试集混淆矩阵（{ckpt['model_name']}，n={len(y_true)}）")

    # 分类报告（csv + txt）
    rows = ["class,precision,recall,f1,test_support"]
    for i, cls in enumerate(CLASSES):
        rows.append(f"{cls},{p[i]:.4f},{r[i]:.4f},{f1[i]:.4f},{int(support[i])}")
    (out_dir / "per_class_metrics.csv").write_text("\n".join(rows), encoding="utf-8")
    (out_dir / "classification_report.txt").write_text(
        classification_report(y_true, y_pred, target_names=CLASSES, digits=4,
                              zero_division=0), encoding="utf-8")

    # 错误案例与低置信度案例
    errors, correct_high = [], []
    for i, path in enumerate(paths):
        order = np.argsort(-probs_all[i])[:3]
        item = {
            "path": path.replace("\\", "/"),
            "file": Path(path).name,
            "true": CLASSES[y_true[i]],
            "pred": CLASSES[y_pred[i]],
            "confidence": round(float(probs_all[i][y_pred[i]]), 4),
            "top3": [{"class": CLASSES[j], "prob": round(float(probs_all[i][j]), 4)}
                     for j in order],
        }
        if y_true[i] != y_pred[i]:
            errors.append(item)
        elif item["confidence"] > 0.99:
            correct_high.append(item)

    metrics = {
        "checkpoint": args.checkpoint,
        "model_name": ckpt["model_name"],
        "exp_name": ckpt["args"]["exp_name"],
        "best_epoch": ckpt["epoch"],
        "img_size": img_size,
        "num_test": len(y_true),
        "accuracy": round(acc, 4),
        "top3_accuracy": round(top3, 4),
        "macro_precision": round(float(macro[0]), 4),
        "macro_recall": round(float(macro[1]), 4),
        "macro_f1": round(float(macro[2]), 4),
        "per_class": {CLASSES[i]: {"precision": round(float(p[i]), 4),
                                   "recall": round(float(r[i]), 4),
                                   "f1": round(float(f1[i]), 4),
                                   "support": int(support[i])}
                      for i in range(len(CLASSES))},
        "confusion_matrix": cm.tolist(),
        "num_errors": len(errors),
        "avg_batch_latency_ms": round(elapsed / max(len(test_loader), 1) * 1000, 1),
        "single_image_latency_ms": None,
        "errors": errors,
        "high_conf_correct": correct_high[:10],
    }

    # 单张图片端到端耗时（重复 20 次取均值，去掉首次预热）
    from PIL import Image
    from model import build_transforms
    tf = build_transforms(img_size, train=False)
    with Image.open(paths[0]) as im:
        tensor = tf(im.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(3):
            model(tensor)
        t1 = time.perf_counter()
        for _ in range(20):
            model(tensor)
        single = (time.perf_counter() - t1) / 20 * 1000
    metrics["single_image_latency_ms"] = round(single, 2)

    (out_dir / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"accuracy={acc:.4f} top3={top3:.4f} macro_f1={metrics['macro_f1']:.4f} "
          f"errors={len(errors)} single_ms={single:.2f}")

    # 错误案例图（最多 6 张）
    if errors:
        show = errors[:6]
        cols = min(3, len(show))
        rows_n = (len(show) + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(4 * cols, 3.4 * rows_n), dpi=170)
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, item in zip(axes, show):
            with Image.open(item["path"]) as im:
                ax.imshow(im.convert("RGB"))
            t3 = "  ".join(f"{t['class']}:{t['prob']:.2f}" for t in item["top3"])
            ax.set_title(f"真实: {item['true']}\n预测: {item['pred']} "
                         f"({item['confidence']:.2f})\nTop3: {t3}", fontsize=8)
        fig.suptitle("测试集错误案例", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / "error_cases.png")
        plt.close(fig)

    # 正确案例图（5 张，高置信度）
    if correct_high:
        show = correct_high[:5]
        fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3.2), dpi=170)
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, item in zip(axes, show):
            with Image.open(item["path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"{item['true']}\n置信度 {item['confidence']:.3f}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "correct_cases.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
