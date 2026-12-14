"""数据集与 DataLoader 封装，训练、评估、推理共用。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import CLASSES, build_transforms


class SteelDefectDataset(Dataset):
    """目录结构: <root>/<split>/<class>/<image>。"""

    def __init__(self, root: str, split: str, img_size: int = 160, train: bool = False):
        self.root = Path(root) / split
        self.transform = build_transforms(img_size, train=train)
        self.samples: List[Tuple[str, int, str]] = []
        for idx, cls in enumerate(CLASSES):
            cls_dir = self.root / cls
            if not cls_dir.exists():
                continue
            for path in sorted(cls_dir.iterdir()):
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((str(path), idx, cls))
        if not self.samples:
            raise FileNotFoundError(f"{self.root} 下没有可用图片，请先运行 prepare_data.py")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, _ = self.samples[index]
        with Image.open(path) as im:
            image = self.transform(im.convert("RGB"))
        return image, label


def build_loaders(data_root: str, img_size: int, batch_size: int,
                  num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = SteelDefectDataset(data_root, "train", img_size, train=True)
    val_ds = SteelDefectDataset(data_root, "val", img_size, train=False)
    test_ds = SteelDefectDataset(data_root, "test", img_size, train=False)

    pin = os.name == "nt"
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=pin, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader, test_loader


def describe_dataset(data_root: str) -> str:
    lines = []
    for split in ("train", "val", "test"):
        total = 0
        detail = []
        for cls in CLASSES:
            n = len(list((Path(data_root) / split / cls).glob("*")))
            total += n
            detail.append(f"{cls}={n}")
        lines.append(f"{split}: total={total} ({', '.join(detail)})")
    return "\n".join(lines)
