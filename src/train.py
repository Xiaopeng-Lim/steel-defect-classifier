"""训练脚本：三组对照实验共用同一份数据划分与评估口径。

示例:
    python src/train.py --exp-name e1_cnn_scratch --model cnn --img-size 128 \
        --epochs 20 --lr 1e-3 --batch-size 32
    python src/train.py --exp-name e2_resnet18_frozen --model resnet18 --img-size 160 \
        --epochs 20 --lr 1e-3 --freeze-backbone
    python src/train.py --exp-name e3_resnet18_cbam_finetune --model resnet18_cbam \
        --img-size 160 --epochs 25 --lr 3e-4 --save-as-best
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import build_loaders          # noqa: E402
from model import (                           # noqa: E402
    CLASSES, build_model, count_parameters, save_model_config,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def freeze_backbone(model: nn.Module) -> int:
    """冻结除分类头以外的全部参数，返回可训练参数量。"""
    for name, param in model.named_parameters():
        param.requires_grad = ("fc" in name)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, all_pred, all_label = 0.0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            all_pred.extend(logits.argmax(1).detach().cpu().tolist())
            all_label.extend(labels.detach().cpu().tolist())
    n = len(all_label)
    return (total_loss / n,
            accuracy_score(all_label, all_pred),
            f1_score(all_label, all_pred, average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--model", default="resnet18_cbam",
                    choices=["cnn", "resnet18", "resnet18_cbam"])
    ap.add_argument("--data-root", default="dataset")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--img-size", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-as-best", action="store_true",
                    help="同时把本次权重写入 models/best_model.pth")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} threads={torch.get_num_threads()} "
          f"torch={torch.__version__}")

    train_loader, val_loader, _ = build_loaders(
        args.data_root, args.img_size, args.batch_size, args.num_workers)
    print(f"[data] train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    model = build_model(args.model, num_classes=len(CLASSES),
                        pretrained=not args.no_pretrained).to(device)
    trainable = count_parameters(model)
    if args.freeze_backbone:
        trainable = freeze_backbone(model)
    print(f"[model] {args.model} 可训练参数={trainable/1e6:.2f}M")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)

    log_dir = Path(args.runs_dir) / args.exp_name
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))
    writer.add_text("config", json.dumps(vars(args), ensure_ascii=False, indent=2), 0)

    Path(args.models_dir).mkdir(parents=True, exist_ok=True)
    best_f1, best_epoch, history = -1.0, -1, []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion,
                                           optimizer, device, train=True)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion,
                                           optimizer, device, train=False)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        writer.add_scalar("Loss/train", tr_loss, epoch)
        writer.add_scalar("Loss/val", va_loss, epoch)
        writer.add_scalar("Accuracy/train", tr_acc, epoch)
        writer.add_scalar("Accuracy/val", va_acc, epoch)
        writer.add_scalar("F1/val_macro", va_f1, epoch)
        writer.add_scalar("LearningRate", lr_now, epoch)
        writer.flush()

        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_acc": tr_acc, "val_acc": va_acc,
                        "val_f1": va_f1, "lr": lr_now})

        improved = va_f1 > best_f1
        if improved:
            best_f1, best_epoch = va_f1, epoch
            ckpt = {
                "model_name": args.model,
                "state_dict": model.state_dict(),
                "classes": CLASSES,
                "img_size": args.img_size,
                "epoch": epoch,
                "val_acc": va_acc,
                "val_f1": va_f1,
                "args": vars(args),
            }
            torch.save(ckpt, Path(args.models_dir) / f"{args.exp_name}_best.pth")
            if args.save_as_best:
                torch.save(ckpt, Path(args.models_dir) / "best_model.pth")

        print(f"[{args.exp_name}] epoch {epoch:02d}/{args.epochs} "
              f"train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
              f"train_acc={tr_acc:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f} "
              f"lr={lr_now:.2e}{' *' if improved else ''}")

    # 超参数与最佳指标写入 summary.json（不在 runs/ 下另建 hparams 子目录，保持日志目录整洁）
    writer.close()

    summary = {
        "exp_name": args.exp_name, "args": vars(args),
        "best_epoch": best_epoch, "best_val_f1": best_f1,
        "best_val_acc": history[best_epoch - 1]["val_acc"] if best_epoch > 0 else None,
        "trainable_params": trainable, "history": history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(log_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if args.save_as_best:
        save_model_config(
            Path(args.models_dir) / "model_config.json",
            model_name=args.model, classes=CLASSES, class_names_cn=None,
            img_size=args.img_size, exp_name=args.exp_name,
            best_epoch=best_epoch, best_val_f1=best_f1,
            trainable_params=trainable,
            normalization={"mean": [0.485, 0.456, 0.406],
                           "std": [0.229, 0.224, 0.225]},
            source_checkpoint=f"{args.exp_name}_best.pth")

    print(f"完成: best_epoch={best_epoch} best_val_f1={best_f1:.4f} "
          f"用时={summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
