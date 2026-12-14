"""数据整理脚本：MD5 去重 → dHash 近重复聚类 → 按簇分层划分 → 生成清单与样例图。

NEU-DET 的 300 张/类图像由少量原始大图裁切而来，直接随机划分会让高度相似的
相邻裁片同时落在训练集与测试集，导致指标虚高。本脚本先用 64 位 dHash 找出
近重复图像，把它们整体划入同一集合，从源头消除跨集合的近邻泄漏。

用法:
    python src/prepare_data.py --source data_raw/NEU-DET --out dataset \
        --train-ratio 0.7 --val-ratio 0.15 --seed 42 --dup-threshold 3
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: Path, size: int = 8) -> np.ndarray:
    """64 位感知哈希，对缩放、亮度变化不敏感，用于发现近重复图像。"""
    with Image.open(path) as im:
        gray = im.convert("L").resize((size + 1, size), Image.LANCZOS)
        arr = np.asarray(gray, dtype=np.int16)
    return np.packbits((arr[:, 1:] > arr[:, :-1]).reshape(-1))


def hamming_matrix(hashes: np.ndarray) -> np.ndarray:
    table = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    n = len(hashes)
    dist = np.zeros((n, n), dtype=np.int16)
    for i in range(n):
        dist[i] = table[np.bitwise_xor(hashes, hashes[i])].sum(1)
    np.fill_diagonal(dist, 999)
    return dist


def cluster_by_hash(hashes: np.ndarray, threshold: int) -> list:
    """并查集：汉明距离不超过阈值的图像归为同一簇。"""
    n = len(hashes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    i_idx, j_idx = np.where(np.triu(hamming_matrix(hashes) <= threshold, 1))
    for a, b in zip(i_idx.tolist(), j_idx.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def collect(source: Path):
    pooled = defaultdict(list)
    for path in source.rglob("*"):
        if path.suffix.lower() not in IMG_EXTS:
            continue
        cls = path.parent.name
        if cls in CLASSES:
            pooled[cls].append(path)
    return pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dup-threshold", type=int, default=3,
                    help="dHash 汉明距离阈值，<= 该值视为近重复（64 位内取 3）")
    ap.add_argument("--samples", type=int, default=12)
    args = ap.parse_args()

    source, out = Path(args.source), Path(args.out)
    if not source.exists():
        raise SystemExit(f"源目录不存在: {source}")
    pooled = collect(source)
    if not pooled:
        raise SystemExit(f"未在 {source} 下找到类别目录，请检查路径")

    # 1) MD5 精确去重
    seen, unique, dup_records = {}, defaultdict(list), []
    for cls in CLASSES:
        for path in sorted(pooled[cls]):
            digest = md5_of(path)
            if digest in seen:
                dup_records.append({"removed": str(path.relative_to(source)).replace("\\", "/"),
                                    "same_as": seen[digest]})
                continue
            seen[digest] = str(path.relative_to(source)).replace("\\", "/")
            unique[cls].append((path, digest))

    # 2) dHash 近重复聚类（每类内部聚类，保证簇不会被拆到不同集合）
    rows, stats, cluster_report = [], {}, {"threshold": args.dup_threshold, "per_class": {}}
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (out / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        items = unique[cls]
        hashes = np.stack([dhash(p) for p, _ in items])
        clusters = cluster_by_hash(hashes, args.dup_threshold)
        cluster_of = {}
        for cid, members in enumerate(clusters):
            for i in members:
                cluster_of[i] = cid

        # 3) 贪心分配：大簇优先，投放到距离目标数量缺口最大的集合
        targets = {
            "train": len(items) * args.train_ratio,
            "val": len(items) * args.val_ratio,
            "test": len(items) - len(items) * args.train_ratio - len(items) * args.val_ratio,
        }
        assigned = {k: [] for k in targets}
        clusters.sort(key=len, reverse=True)
        for cluster in clusters:
            split = max(targets, key=lambda k: targets[k] - len(assigned[k]))
            assigned[split].extend(cluster)

        stats[cls] = {k: len(v) for k, v in assigned.items()}
        stats[cls]["total"] = len(items)
        stats[cls]["clusters"] = len(clusters)
        stats[cls]["largest_cluster"] = max(len(c) for c in clusters)
        cluster_report["per_class"][cls] = {
            "clusters": len(clusters),
            "largest": max(len(c) for c in clusters),
            "near_duplicate_pairs": int(sum(len(c) * (len(c) - 1) // 2 for c in clusters)),
        }

        for split, idxs in assigned.items():
            for i in idxs:
                path, digest = items[i]
                dst = out / split / cls / path.name
                shutil.copy2(path, dst)
                with Image.open(dst) as im:
                    w, h = im.size
                    mode = im.mode
                rows.append({
                    "relative_path": f"{split}/{cls}/{path.name}",
                    "split": split,
                    "label": cls,
                    "md5": digest,
                    "dhash": hashes[i].tobytes().hex(),
                    "cluster_id": f"{cls}-{cluster_of[i]}",
                    "width": w,
                    "height": h,
                    "color_mode": mode,
                    "source_file": str(path.relative_to(source)).replace("\\", "/"),
                })

    # 4) 跨集合近重复校验
    all_hash, all_split, all_label = [], [], []
    for r in rows:
        all_hash.append(np.frombuffer(bytes.fromhex(r["dhash"]), dtype=np.uint8))
        all_split.append(r["split"])
        all_label.append(r["label"])
    hm = hamming_matrix(np.stack(all_hash))
    split_arr = np.array(all_split)
    label_arr = np.array(all_label)
    near = hm <= args.dup_threshold
    cross = near & (split_arr[:, None] != split_arr[None, :])
    same_class_cross = cross & (label_arr[:, None] == label_arr[None, :])
    cluster_report["cross_split_near_duplicates_same_class"] = int(same_class_cross.sum() // 2)
    cluster_report["cross_split_near_duplicates_any_class"] = int(cross.sum() // 2)

    # 5) 清单
    with open(out / "dataset_manifest.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 6) 样例图（每类 2 张，取自测试集）
    sample_dir = out / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        picks = [r for r in rows if r["label"] == cls and r["split"] == "test"]
        for r in picks[: args.samples // len(CLASSES)]:
            src = out / r["relative_path"]
            shutil.copy2(src, sample_dir / f"{cls}__{src.name}")

    with open(out / "statistics.json", "w", encoding="utf-8") as f:
        json.dump({
            "source": str(source),
            "seed": args.seed,
            "ratios": {"train": args.train_ratio, "val": args.val_ratio,
                       "test": round(1 - args.train_ratio - args.val_ratio, 4)},
            "per_class": stats,
            "total": sum(v["total"] for v in stats.values()),
            "md5_duplicates_removed": len(dup_records),
            "duplicate_list": dup_records[:50],
            "dedup": cluster_report,
        }, f, ensure_ascii=False, indent=2)

    print(f"完成：入库 {len(rows)} 张，MD5 去重 {len(dup_records)} 张，"
          f"dHash 阈值 {args.dup_threshold} 下同类跨集合近重复对 "
          f"{cluster_report['cross_split_near_duplicates_same_class']} 对，"
          f"跨类近重复对 {cluster_report['cross_split_near_duplicates_any_class']} 对")
    for cls in CLASSES:
        s = stats[cls]
        print(f"  {cls:<16} train={s['train']:>3} val={s['val']:>3} test={s['test']:>3} "
              f"total={s['total']:>3} 簇={s['clusters']:>3} 最大簇={s['largest_cluster']}")


if __name__ == "__main__":
    main()
