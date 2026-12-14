"""训练完成后的统一后处理：曲线图、示意图、三组实验评估、鲁棒性测试、模型文件信息。

用法:
    python src/postprocess.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
EXPS = ["e1_cnn_scratch", "e2_resnet18_frozen", "e3_resnet18_cbam_finetune"]


def run(args):
    print(">>", " ".join(str(a) for a in args))
    subprocess.run([PY, "-u", *map(str, args)], cwd=ROOT, check=True)


def main():
    fig = ROOT / "report" / "figures"
    fig.mkdir(parents=True, exist_ok=True)

    run(["src/plot_curves.py", "--runs-dir", "runs", "--out-dir", "report/figures"])
    run(["src/make_figures.py", "--out-dir", "report/figures", "--data-root", "dataset"])

    for exp in EXPS:
        out_dir = fig / f"eval_{exp}"
        run(["src/evaluate.py",
             "--checkpoint", f"models/{exp}_best.pth",
             "--out-dir", str(out_dir)])
        run(["src/robustness_test.py",
             "--checkpoint", f"models/{exp}_best.pth",
             "--out", str(fig / f"robustness_{exp}.json")])

    # 最终模型（best_model.pth）单独评估一次，写入 figures 根目录
    run(["src/evaluate.py", "--checkpoint", "models/best_model.pth",
         "--out-dir", str(fig)])

    # 模型文件信息
    info = {}
    for name in ["best_model.pth", *[f"{e}_best.pth" for e in EXPS]]:
        p = ROOT / "models" / name
        if not p.exists():
            continue
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        n_params = sum(v.numel() for v in ckpt["state_dict"].values()
                       if hasattr(v, "numel"))
        info[name] = {
            "size_mb": round(p.stat().st_size / 1e6, 2),
            "model_name": ckpt["model_name"],
            "epoch": ckpt["epoch"],
            "img_size": ckpt["img_size"],
            "val_acc": round(float(ckpt.get("val_acc", 0)), 4),
            "val_f1": round(float(ckpt.get("val_f1", 0)), 4),
            "state_dict_tensors": len(ckpt["state_dict"]),
            "state_dict_elements": int(n_params),
            "keys": sorted(ckpt.keys()),
        }
    (fig / "model_files.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
