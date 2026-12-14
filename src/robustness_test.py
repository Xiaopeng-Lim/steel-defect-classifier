"""鲁棒性测试：在测试集上叠加不同退化（亮度、噪声、模糊、JPEG 压缩），
考察模型在产线非理想成像条件下的表现。

用法:
    python src/robustness_test.py --checkpoint models/best_model.pth
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import SteelDefectDataset  # noqa: E402
from model import build_model, build_transforms  # noqa: E402


def corrupt(image: Image.Image, kind: str) -> Image.Image:
    if kind == "bright_dark":
        return ImageEnhance.Brightness(image).enhance(0.45)
    if kind == "bright_bright":
        return ImageEnhance.Brightness(image).enhance(1.8)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1.8))
    if kind == "noise":
        arr = np.asarray(image).astype(np.float32) / 255.0
        arr = np.clip(arr + np.random.normal(0, 0.06, arr.shape), 0, 1)
        return Image.fromarray((arr * 255).astype(np.uint8))
    if kind == "jpeg":
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=25)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "occlude":
        arr = np.asarray(image).copy()
        h, w = arr.shape[:2]
        arr[h // 4: h // 4 + h // 3, w // 4: w // 4 + w // 3] = 128
        return Image.fromarray(arr)
    raise ValueError(kind)


def evaluate(model, ds, transform, device, kind=None):
    correct, total = 0, 0
    for path, label, _ in ds.samples:
        with Image.open(path) as im:
            image = im.convert("RGB")
            if kind:
                image = corrupt(image, kind)
            tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(F.softmax(model(tensor), dim=1).argmax(1))
        correct += int(pred == label)
        total += 1
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/best_model.pth")
    ap.add_argument("--data-root", default="dataset")
    ap.add_argument("--out", default="report/figures/robustness.json")
    args = ap.parse_args()

    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]),
                        pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    transform = build_transforms(ckpt["img_size"], train=False)

    ds = SteelDefectDataset(args.data_root, "test", ckpt["img_size"], train=False)
    results = {}
    for kind in [None, "bright_dark", "bright_bright", "blur", "noise", "jpeg", "occlude"]:
        acc = evaluate(model, ds, transform, device, kind)
        key = kind or "clean"
        results[key] = round(acc, 4)
        print(f"{key:<14} accuracy={acc:.4f}")

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
