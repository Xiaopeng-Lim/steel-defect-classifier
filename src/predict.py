"""单张图片推理：命令行验证 best_model.pth 是否可用。

用法:
    python src/predict.py --image dataset/test/crazing/xxx.jpg
    python src/predict.py --image path/to/a.jpg --topk 3 --repeat 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import CLASS_ADVICE, CLASS_NAMES_CN, build_model, build_transforms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", default="models/best_model.pth")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=10, help="重复推理次数，用于测耗时")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]),
                        pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    transform = build_transforms(ckpt["img_size"], train=False)
    with Image.open(args.image) as im:
        image = im.convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        model(tensor)  # 预热
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            logits = model(tensor)
        latency = (time.perf_counter() - t0) / args.repeat * 1000
        probs = F.softmax(logits, dim=1)[0].cpu()

    order = torch.argsort(probs, descending=True)[: args.topk]
    result = {
        "image": args.image,
        "image_size": list(image.size),
        "model": ckpt["model_name"],
        "epoch": ckpt["epoch"],
        "prediction": ckpt["classes"][order[0]],
        "class_cn": CLASS_NAMES_CN[ckpt["classes"][order[0]]],
        "confidence": round(float(probs[order[0]]), 4),
        "advice": CLASS_ADVICE[ckpt["classes"][order[0]]],
        "topk": [{"class": ckpt["classes"][i],
                  "class_cn": CLASS_NAMES_CN[ckpt["classes"][i]],
                  "prob": round(float(probs[i]), 4)} for i in order],
        "latency_ms": round(latency, 2),
        "device": str(device),
    }

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"图片: {result['image']}  尺寸: {result['image_size']}")
    print(f"模型: {result['model']} (best epoch {result['epoch']})  设备: {device}")
    print(f"预测: {result['prediction']} / {result['class_cn']}  "
          f"置信度 {result['confidence']:.4f}")
    print("Top-k:")
    for item in result["topk"]:
        print(f"  {item['class']:<16} {item['class_cn']:<8} {item['prob']:.4f}")
    print(f"单图推理耗时: {result['latency_ms']:.2f} ms")
    print(f"质检建议: {result['advice']}")


if __name__ == "__main__":
    main()
