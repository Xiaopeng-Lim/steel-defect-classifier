"""模型定义：自定义轻量 CNN、ResNet18 迁移模型与 CBAM 注意力版本。

训练、评估、单图推理与 Flask 服务统一从这里导入模型结构，
避免出现多份结构不一致而导致 load_state_dict 失败。
"""
from __future__ import annotations

import json
import os
from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision import models
from torchvision import transforms

# 类别顺序必须在训练、评估、推理、前端四处保持一致
CLASSES: List[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

CLASS_NAMES_CN = {
    "crazing": "龟裂",
    "inclusion": "夹杂物",
    "patches": "斑块",
    "pitted_surface": "麻点(凹坑)",
    "rolled-in_scale": "氧化铁皮压入",
    "scratches": "划伤",
}

# 每个缺陷类别在质检环节的处理建议，前端结果区直接展示
CLASS_ADVICE = {
    "crazing": "表面网状微裂纹，多为轧制应力集中所致，建议判为降级品并复检裂纹深度。",
    "inclusion": "基体内嵌非金属夹杂，易成为疲劳裂纹源，建议直接判废或改判非承力用途。",
    "patches": "局部氧化斑块，影响涂镀附着力，建议增加酸洗工序后复检。",
    "pitted_surface": "密集凹坑，多为除鳞不彻底造成，建议复判表面粗糙度并降级使用。",
    "rolled-in_scale": "氧化铁皮被压入基体，属不可修复缺陷，建议判废。",
    "scratches": "线性划伤，需结合深度判定，浅划伤可修磨，深划伤建议降级。",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# 注意力模块：CBAM（通道注意力 + 空间注意力）
# --------------------------------------------------------------------------- #
class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sigmoid(w)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        w = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * w


class CBAM(nn.Module):
    """先做通道重标定，再做空间重标定，二者串行。"""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


# --------------------------------------------------------------------------- #
# 实验一：自定义轻量 CNN（不使用预训练权重，用于建立基线）
# --------------------------------------------------------------------------- #
class SteelDefectCNN(nn.Module):
    def __init__(self, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32),     # 128 -> 64
            block(32, 64),    # 64  -> 32
            block(64, 128),   # 32  -> 16
            block(128, 256),  # 16  -> 8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


# --------------------------------------------------------------------------- #
# 实验二/三：ResNet18 迁移模型，实验三在残差块中插入 CBAM
# --------------------------------------------------------------------------- #
class CBAMBasicBlock(nn.Module):
    """与 torchvision BasicBlock 结构一致，只在残差相加前多一个 CBAM。"""

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("CBAMBasicBlock 只支持 groups=1 与 base_width=64")
        if dilation > 1:
            raise NotImplementedError("CBAMBasicBlock 不支持 dilation>1")

        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = norm_layer(planes)
        self.cbam = CBAM(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.relu(out + identity)
        return out


class SteelResNet18(nn.Module):
    """ResNet18 主干 + 自定义分类头，可选 CBAM 注意力。"""

    def __init__(self, num_classes: int = 6, use_cbam: bool = False,
                 pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        if use_cbam:
            net = models.resnet18(weights=None, norm_layer=nn.BatchNorm2d)
            # 用 CBAMBasicBlock 重建四个 stage，权重随后按名称加载
            net.layer1 = self._rebuild(net.layer1, CBAMBasicBlock)
            net.layer2 = self._rebuild(net.layer2, CBAMBasicBlock)
            net.layer3 = self._rebuild(net.layer3, CBAMBasicBlock)
            net.layer4 = self._rebuild(net.layer4, CBAMBasicBlock)
            if pretrained:
                ref = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                missing, unexpected = self._load_backbone(net, ref.state_dict())
                print(f"[CBAM] 预训练权重加载完成，未匹配键 {len(missing)} 个，"
                      f"多余键 {len(unexpected)} 个（CBAM 参数为随机初始化）")
        else:
            net = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )

        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = net

    @staticmethod
    def _rebuild(stage: nn.Sequential, block_cls) -> nn.Sequential:
        layers = []
        for module in stage:
            new_block = block_cls(
                module.conv1.in_channels,
                module.conv1.out_channels,
                stride=module.stride,
                downsample=module.downsample,
            )
            new_block.load_state_dict(module.state_dict(), strict=False)
            layers.append(new_block)
        return nn.Sequential(*layers)

    @staticmethod
    def _load_backbone(net: nn.Module, state_dict: dict) -> Tuple[List[str], List[str]]:
        own = net.state_dict()
        loadable = {k: v for k, v in state_dict.items()
                    if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in loadable]
        net.load_state_dict(loadable, strict=False)
        return missing, []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# --------------------------------------------------------------------------- #
# 统一构建入口
# --------------------------------------------------------------------------- #
def build_model(name: str, num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name == "cnn":
        return SteelDefectCNN(num_classes=num_classes)
    if name in ("resnet18", "resnet18_pretrained"):
        return SteelResNet18(num_classes=num_classes, use_cbam=False, pretrained=pretrained)
    if name in ("resnet18_cbam", "cbam"):
        return SteelResNet18(num_classes=num_classes, use_cbam=True, pretrained=pretrained)
    raise ValueError(f"未知模型: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_transforms(img_size: int = 160, train: bool = True) -> transforms.Compose:
    """训练/评估/推理共用同一套归一化参数，只在增强上区分。"""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),   # 缺陷无固定方向，上下翻转同样合理
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_class_info(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_model_config(path: str, **kwargs) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(kwargs, f, ensure_ascii=False, indent=2)
