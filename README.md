# 钢材表面缺陷智能分类系统（Steel Surface Defect Classifier）

基于 PyTorch 的热轧带钢表面缺陷六分类系统：使用 NEU-DET 真实工业图像，训练
ResNet18 + CBAM 注意力模型，用 TensorBoard 记录三组对照实验，并通过 Flask +
原生 HTML/CSS/JavaScript 页面提供实时上传检测。

- 任务类型：图像分类（6 类：龟裂、夹杂物、斑块、麻点、氧化铁皮压入、划伤）
- 数据集：NEU-DET（东北大学热轧带钢表面缺陷数据集），6 类 × 300 张 = 1800 张
- 模型：ResNet18（ImageNet 预训练）+ CBAM（通道注意力 + 空间注意力），11.27 M 参数
- 最终权重：`models/best_model.pth`（11.27 M 参数，45.2 MB）
- 网络输入：3 × 160 × 160，ImageNet 均值方差归一化
- 实测结果：测试集 270 张，Top-1 准确率 99.63%、Top-3 100%、Macro-F1 0.9963，CPU 单图推理 17.5 ms

## 1. 项目简介

钢铁热轧产线的带钢表面会出现龟裂、夹杂、麻点、划伤等缺陷，人工目检受光照、
疲劳和节拍影响，漏检率不稳定。本项目以"单张表面图像 → 缺陷类别 → 质检建议"
为目标，完成真实数据整理、迁移学习训练、TensorBoard 过程监控、最佳权重保存、
单图推理与网页实时展示的完整闭环。

## 2. 开源平台项目地址

- 平台：GitHub / Gitee（提交前请把本仓库推送到自己的账号并替换下面的链接）
- 项目地址：`https://github.com/<your-account>/steel-defect-classifier`
- 仓库可见性：公开（或已向评阅教师授权访问）

> 仓库需保留完整提交历史，至少包含数据整理、训练脚本、前端页面、报告四次以上提交。

## 3. 环境安装

```bash
# 建议 Python 3.9 ~ 3.11，CPU 环境即可完成训练（本项目实测三组实验串行训练共约 21 分钟）
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# CPU 版 PyTorch（有 GPU 时把 /cpu 换成 /cu121，并安装对应驱动版本）
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 4. 数据集获取

原始数据：NEU-DET（Northeastern University Surface Defect Database），
公开用于科研与教学，原始发布页 `http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html`。
本项目使用其六分类版本（每类 300 张、200×200 灰度图，共 1800 张）。
若拿到的是原始目录（`crazing/`、`inclusion/` 等六个子目录），按下列步骤整理：

```bash
# 1) 把六个类别目录放到 data_raw/<任意子目录>/ 下
# 2) 去重 + 分层划分（7:1.5:1.5，随机种子 42）
python src/prepare_data.py --source data_raw --out dataset --seed 42
```

整理后的目录为：

```
dataset/
├─ train/  crazing/ inclusion/ patches/ pitted_surface/ rolled-in_scale/ scratches/
├─ val/    ...（同上）
├─ test/   ...（同上）
├─ samples/             # 12 张页面示例图
├─ dataset_manifest.csv # 每张图的相对路径、类别、MD5、尺寸
└─ statistics.json      # 每类划分数量与去重记录
```

`dataset/` 已随压缩包提交（约 27 MB），无需重新下载即可复现训练与评估。

## 5. 模型训练

```bash
# 实验一：自定义轻量 CNN（不使用预训练权重，128×128）
python src/train.py --exp-name e1_cnn_scratch --model cnn --img-size 128 \
  --epochs 15 --lr 1e-3 --batch-size 32

# 实验二：ResNet18 冻结主干，仅训练分类头（160×160）
python src/train.py --exp-name e2_resnet18_frozen --model resnet18 --img-size 160 \
  --epochs 15 --lr 1e-3 --batch-size 32 --freeze-backbone

# 实验三：ResNet18 + CBAM 全量微调（最终模型，写入 models/best_model.pth）
python src/train.py --exp-name e3_resnet18_cbam_finetune --model resnet18_cbam \
  --img-size 160 --epochs 20 --lr 3e-4 --batch-size 32 --save-as-best
```

每次训练会在 `runs/<exp-name>/` 写入 TensorBoard 事件与 `summary.json`，
在 `models/` 写入 `<exp-name>_best.pth`（按验证集 Macro-F1 选择最佳 Epoch）。

## 6. 模型评估

```bash
python src/evaluate.py --checkpoint models/best_model.pth
```

输出到 `report/figures/`：`test_metrics.json`、`per_class_metrics.csv`、
`classification_report.txt`、`confusion_matrix.png`、`error_cases.png`、`correct_cases.png`。

## 7. TensorBoard

```bash
tensorboard --logdir runs --port 6006
# 浏览器访问 http://localhost:6006 ，SCALARS 页可看到三条实验记录
```

曲线另可离线导出为图片（报告插图使用同一数据源）：

```bash
python src/plot_curves.py --runs-dir runs --out-dir report/figures
```

## 8. 单张图片推理

```bash
python src/predict.py --image dataset/test/crazing/<任意图片>.jpg --topk 3
```

## 9. 前端启动

```bash
python src/app.py
# 浏览器访问 http://127.0.0.1:5000
```

页面功能：点击或拖拽上传、图片预览、格式与 10 MB 大小校验、实时调用 `/predict`、
显示类别（中英文）、置信度、Top-3 概率条、推理耗时、质检建议、低置信度提示、
"重新选择 / 再次预测"按钮、模型版本与状态。

调试与演示时可用深链直接触发一次真实推理（结果仍由 `/predict` 返回，不是写死的）：
`http://127.0.0.1:5000/?sample=crazing__crazing_236.jpg` 或 `/?demo=1`（取第一张示例图）。

接口一览：

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| GET | `/` | 检测页面 |
| POST | `/predict` | 上传图片并返回类别、置信度、Top-3、耗时 |
| GET | `/health` | 服务与模型加载状态 |
| GET | `/model-info` | 模型名称、版本、参数量、类别、设备 |
| GET | `/samples` | 示例图片清单 |
| GET | `/sample/<name>` | 示例图片文件 |

## 10. 模型文件说明

| 文件 | 说明 |
| --- | --- |
| `models/best_model.pth` | 最佳权重，含 `state_dict`、`classes`、`img_size`、`epoch`、`val_f1`、训练参数 |
| `models/model_config.json` | 类别顺序、输入尺寸、归一化参数、最佳 Epoch |
| `models/e1_cnn_scratch_best.pth` | 实验一最佳权重（对比用） |
| `models/e2_resnet18_frozen_best.pth` | 实验二最佳权重（对比用） |

加载方式：

```python
import torch
from src.model import build_model

ckpt = torch.load("models/best_model.pth", map_location="cpu")
model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]), pretrained=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()
```

## 11. 目录结构

```
steel-defect-classifier/
├─ README.md
├─ requirements.txt
├─ source_repository.txt
├─ src/
│  ├─ prepare_data.py   # 去重、划分、清单
│  ├─ data_utils.py     # Dataset / DataLoader
│  ├─ model.py          # CBAM、自定义 CNN、ResNet18
│  ├─ train.py          # 训练 + TensorBoard
│  ├─ evaluate.py       # 测试指标 + 混淆矩阵 + 错误案例
│  ├─ predict.py        # 单图推理
│  ├─ plot_curves.py    # 从 runs/ 导出曲线图
│  └─ app.py            # Flask 服务
├─ frontend/{index.html, style.css, script.js}
├─ dataset/{train,val,test,samples, dataset_manifest.csv}
├─ runs/{e1_.., e2_.., e3_..}/   # TensorBoard 日志
├─ models/best_model.pth
├─ report/                       # 项目设计报告与插图
└─ video/                        # 演示视频或网盘链接
```

## 12. 已知问题

1. 训练使用 CPU（无 CUDA 环境），`ResNet18 + CBAM` 单 Epoch 约 35 s；Windows 下
   `--num-workers` 建议保持 0，多进程会与 OpenMP 线程争抢，实测单轮耗时反而增加数倍。
2. 样本量较小（每类 300 张），测试集仅 270 张，个别类别的召回率波动约 ±2%；
   报告中已给出混淆矩阵与错误案例分析。
3. 模型只做"整图单缺陷"分类，不定位缺陷位置；一张图存在多种缺陷时输出的是主导类别。
4. 低照度、强烈反光、严重油污的图像置信度会明显下降，页面会提示人工复检。
5. `rolled-in_scale` 与 `inclusion` 在视觉上高度相似，是最主要的混淆来源。
