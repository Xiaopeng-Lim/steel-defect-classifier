"""Flask 推理服务：加载 best_model.pth，为前端页面提供实时预测接口。

启动:
    python src/app.py            # 默认 http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import json
import sys
import time
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import (  # noqa: E402
    CLASS_ADVICE, CLASS_NAMES_CN, CLASSES, build_model, build_transforms,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.pth"
CONFIG_PATH = ROOT / "models" / "model_config.json"
FRONTEND_DIR = ROOT / "frontend"
SAMPLE_DIR = ROOT / "dataset" / "samples"

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_BYTES = 10 * 1024 * 1024
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

STATE: dict = {}


def load_model() -> None:
    """服务启动时加载一次模型并常驻内存；失败则拒绝启动。"""
    if not MODEL_PATH.exists():
        raise SystemExit(f"模型文件不存在: {MODEL_PATH}\n请先运行 src/train.py 生成 best_model.pth")

    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]),
                        pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()

    config = {}
    if CONFIG_PATH.exists():
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    STATE.update({
        "model": model,
        "classes": ckpt["classes"],
        "img_size": ckpt["img_size"],
        "transform": build_transforms(ckpt["img_size"], train=False),
        "model_name": ckpt["model_name"],
        "epoch": ckpt["epoch"],
        "val_f1": ckpt.get("val_f1"),
        "version": f"{ckpt['model_name']}-ep{ckpt['epoch']}",
        "exp_name": ckpt["args"]["exp_name"],
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "device": str(DEVICE),
        "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": config,
    })
    print(f"[startup] 模型加载完成 {MODEL_PATH.name} "
          f"({STATE['version']}, {STATE['params_m']}M 参数, device={DEVICE})")


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": "model" in STATE,
                    "device": str(DEVICE)})


@app.get("/model-info")
def model_info():
    return jsonify({
        "project": "钢材表面缺陷智能分类系统",
        "model_name": STATE["model_name"],
        "model_version": STATE["version"],
        "exp_name": STATE["exp_name"],
        "best_epoch": STATE["epoch"],
        "val_macro_f1": STATE["val_f1"],
        "params_million": STATE["params_m"],
        "img_size": STATE["img_size"],
        "num_classes": len(STATE["classes"]),
        "classes": [{"en": c, "cn": CLASS_NAMES_CN.get(c, c)} for c in STATE["classes"]],
        "device": STATE["device"],
        "pretrained": "ImageNet-1K 预训练 + 本项目数据微调",
        "loaded_at": STATE["loaded_at"],
    })


@app.get("/samples")
def samples():
    """返回数据集样例图清单，页面“示例图片”区域点击即可体验。"""
    if not SAMPLE_DIR.exists():
        return jsonify({"samples": []})
    items = []
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in ALLOWED_EXT:
            cls = path.name.split("__")[0]
            items.append({"name": path.name, "class": cls,
                          "class_cn": CLASS_NAMES_CN.get(cls, cls),
                          "url": f"/sample/{path.name}"})
    return jsonify({"samples": items[:12]})


@app.get("/sample/<name>")
def sample(name: str):
    """返回数据集样例图，供页面“示例图片”区域使用。"""
    path = SAMPLE_DIR / name
    if not path.exists() or path.suffix.lower() not in ALLOWED_EXT:
        return jsonify({"error": "样例不存在"}), 404
    return send_from_directory(SAMPLE_DIR, name)


@app.post("/predict")
def predict():
    t_start = time.perf_counter()

    if "file" not in request.files:
        return jsonify({"error": "未接收到文件，请选择一张图片"}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "文件名为空"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"error": f"不支持的文件类型 {ext}，仅支持 JPG/PNG/BMP/WEBP"}), 400

    raw = file.read()
    if len(raw) == 0:
        return jsonify({"error": "文件内容为空"}), 400
    if len(raw) > MAX_BYTES:
        return jsonify({"error": "图片超过 10 MB 限制"}), 413

    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            image = im.convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "文件不是有效的图片，或已损坏"}), 400

    tensor = STATE["transform"](image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = STATE["model"](tensor)
        probs = F.softmax(logits, dim=1)[0].cpu()

    order = torch.argsort(probs, descending=True)[:3]
    top3 = [{"class": STATE["classes"][i],
             "class_cn": CLASS_NAMES_CN.get(STATE["classes"][i], ""),
             "prob": round(float(probs[i]), 4)} for i in order]
    best = top3[0]
    latency = (time.perf_counter() - t_start) * 1000

    print(f"[predict] req={uuid.uuid4().hex[:8]} size={image.size} "
          f"pred={best['class']} p={best['prob']:.4f} {latency:.1f}ms")

    return jsonify({
        "prediction": best["class"],
        "class_cn": best["class_cn"],
        "confidence": best["prob"],
        "top3": top3,
        "advice": CLASS_ADVICE.get(best["class"], ""),
        "latency_ms": round(latency, 1),
        "model_version": STATE["version"],
        "image_size": list(image.size),
        "low_confidence": best["prob"] < 0.60,
        "warning": ("置信度偏低，建议人工复检" if best["prob"] < 0.60 else ""),
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "图片超过 10 MB 限制，请压缩后重试"}), 413


@app.errorhandler(500)
def server_error(_):
    return jsonify({"error": "服务内部错误，请查看后端日志"}), 500


if __name__ == "__main__":
    load_model()
    print(f"[startup] 前端目录: {FRONTEND_DIR}")
    app.run(host="127.0.0.1", port=5000, debug=False)
