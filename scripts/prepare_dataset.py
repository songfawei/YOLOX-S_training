"""从原始目录生成规范数据集（开发文档 §5.2 / §7.2 步骤 1）。

支持两种输入：
1. 图与 xml **同目录**（当前 `测试图片/`）→ 自动拆分到 images/ 与 annotations/；
2. 已符合 `datasets/<name>/` 规范 → 只生成 train.txt / val.txt。

划分：`--val-ratio 0.2 --seed 0`，按**文件名哈希**稳定排序 + 类别分层（保证每类在 train 至少 1 个框）。

用法：
    python scripts/prepare_dataset.py --src "测试图片" --dst datasets/demo --val-ratio 0.2 --seed 0
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.data.dataset import IMG_EXTS, PROJECT_ROOT, parse_voc  # noqa: E402

ANN_EXT = ".xml"


# ------------------------------------------------------------------ 输入扫描
def scan_pairs(src: Path):
    """返回 [(img, ann)]；兼容扁平目录与已规范目录。"""
    pairs = []

    if (src / "images").is_dir():
        for img in sorted((src / "images").rglob("*")):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            ann = img.with_suffix(ANN_EXT)
            if not ann.is_file():
                cand = src / "annotations" / img.parent.name / (img.stem + ANN_EXT)
                if cand.is_file():
                    ann = cand
            if ann.is_file():
                pairs.append((img, ann))
        return pairs

    for img in sorted(src.iterdir()):
        if img.suffix.lower() in IMG_EXTS:
            ann = img.with_suffix(ANN_EXT)
            if ann.is_file():
                pairs.append((img, ann))
    return pairs


def stable_key(p: Path):
    """按文件名哈希排序：重跑结果一致，不随文件系统顺序漂移。"""
    return hashlib.md5(p.name.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ 分层划分
def stratified_split(pairs, val_ratio=0.2, seed=0):
    n = len(pairs)
    n_val = int(n * val_ratio)  # floor，184 × 0.2 = 36

    classes_per = []
    for _, ann in pairs:
        _, _, _, names, _ = parse_voc(ann)
        classes_per.append(set(names))

    counts = defaultdict(list)
    for i, s in enumerate(classes_per):
        for c in s:
            counts[c].append(i)

    # 只出现在 1 张图里的类 → 该图必须留在 train（否则训练集无该类正样本）
    scarce = {i for i, s in enumerate(classes_per) for c in s if len(counts[c]) <= 1}

    order = sorted(range(n), key=lambda i: stable_key(pairs[i][0]))
    remaining = {c: len(v) for c, v in counts.items()}

    val_idx = []
    for i in order:
        if len(val_idx) >= n_val:
            break
        if i in scarce:
            continue
        # 放进 val 后，若某类在 train 的图数会归零 → 跳过
        if any(remaining[c] <= 1 for c in classes_per[i]):
            continue
        val_idx.append(i)
        for c in classes_per[i]:
            remaining[c] -= 1

    val_set = set(val_idx)
    train_idx = [i for i in range(n) if i not in val_set]

    # 兜底：类别约束导致 val 不足时，把剩余可搬的图补进去
    if len(val_idx) < n_val:
        for i in order:
            if len(val_idx) >= n_val:
                break
            if i in val_set:
                continue
            val_idx.append(i)
            val_set.add(i)
        train_idx = [i for i in range(n) if i not in val_set]

    return train_idx, val_idx


# ------------------------------------------------------------------ 落地
def link_or_copy(src: Path, dst: Path, stats):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)  # NTFS 同盘硬链接，零额外空间
        stats["hardlink"] += 1
    except OSError:
        shutil.copy2(src, dst)
        stats["copy"] += 1


def to_rel(p: Path):
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def summarize(pairs, idxs, class_names):
    counts = Counter()
    w_list, h_list, bw_list, bh_list = [], [], [], []
    for i in idxs:
        img, ann = pairs[i]
        h, w, boxes, names, _ = parse_voc(ann)
        counts.update(names)
        w_list.append(w)
        h_list.append(h)
        if len(boxes):
            bw_list.extend((boxes[:, 2] - boxes[:, 0]).tolist())
            bh_list.extend((boxes[:, 3] - boxes[:, 1]).tolist())
    return counts, (w_list, h_list, bw_list, bh_list)


def main():
    ap = argparse.ArgumentParser(description="原始标注目录 → 规范数据集（硬链接 + 分层划分 + stats.json）")
    ap.add_argument("--src", required=True, help="原始目录（图+xml 同目录，或已规范目录）")
    ap.add_argument("--dst", required=True, help="目标数据集目录，如 datasets/demo")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0, help="保留参数：划分以文件名哈希为准，seed 不改变结果")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = PROJECT_ROOT / src
    dst = Path(args.dst)
    if not dst.is_absolute():
        dst = PROJECT_ROOT / dst

    if not src.is_dir():
        raise SystemExit(f"源目录不存在: {src}")

    pairs = scan_pairs(src)
    if not pairs:
        raise SystemExit(
            f"在 {src} 下没找到『图片 + 同名 .xml』。\n"
            "  支持两种输入：①图与 xml 同目录；②已是 datasets/<name>/images + annotations 结构。"
        )

    train_idx, val_idx = stratified_split(pairs, args.val_ratio, args.seed)

    class_names = sorted({n for _, ann in pairs for n in parse_voc(ann)[3]})
    link_stats = {"hardlink": 0, "copy": 0}

    for split, idxs in (("train", train_idx), ("val", val_idx)):
        for i in idxs:
            img, ann = pairs[i]
            link_or_copy(img, dst / "images" / split / img.name, link_stats)
            link_or_copy(ann, dst / "annotations" / split / ann.name, link_stats)

    # 清单文件：相对项目根的路径（dataset 读取时按项目根解析，见 §5.2）
    for split, idxs, fname in (("train", train_idx, "train.txt"), ("val", val_idx, "val.txt")):
        lines = [to_rel(dst / "images" / split / pairs[i][0].name) for i in idxs]
        (dst / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- 统计
    cnt_all, geo_all = summarize(pairs, list(range(len(pairs))), class_names)
    cnt_tr, _ = summarize(pairs, train_idx, class_names)
    cnt_va, _ = summarize(pairs, val_idx, class_names)

    w_arr, h_arr = np.array(geo_all[0], np.float32), np.array(geo_all[1], np.float32)
    aspects = w_arr / h_arr
    bw, bh = np.array(geo_all[2], np.float32), np.array(geo_all[3], np.float32)

    stats = {
        "source": to_rel(src),
        "num_images": len(pairs),
        "num_boxes": int(sum(cnt_all.values())),
        "num_train": len(train_idx),
        "num_val": len(val_idx),
        "val_ratio": args.val_ratio,
        "class_names": class_names,
        "class_counts": {c: int(cnt_all.get(c, 0)) for c in class_names},
        "class_counts_train": {c: int(cnt_tr.get(c, 0)) for c in class_names},
        "class_counts_val": {c: int(cnt_va.get(c, 0)) for c in class_names},
        "image_size": {
            "width_min": int(w_arr.min()),
            "width_max": int(w_arr.max()),
            "height_min": int(h_arr.min()),
            "height_max": int(h_arr.max()),
            "aspect_min": round(float(aspects.min()), 3),
            "aspect_max": round(float(aspects.max()), 3),
            "aspect_median": round(float(np.median(aspects)), 3),
        },
        "box_size": {
            "mean_wh": [round(float(bw.mean()), 1), round(float(bh.mean()), 1)],
            "median_wh": [round(float(np.median(bw)), 1), round(float(np.median(bh)), 1)],
            "min_wh": [round(float(bw.min()), 1), round(float(bh.min()), 1)],
            "max_wh": [round(float(bw.max()), 1), round(float(bh.max()), 1)],
        },
        "split": {
            "train": [pairs[i][0].name for i in train_idx],
            "val": [pairs[i][0].name for i in val_idx],
        },
        "link": link_stats,
    }
    (dst / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 输出
    print(f"源目录    : {src}")
    print(f"输出目录  : {dst}")
    print(f"图片/框数 : {len(pairs)} 张 / {stats['num_boxes']} 框")
    print(f"划分      : train {len(train_idx)} / val {len(val_idx)}（val_ratio={args.val_ratio}，floor 取整）")
    print(f"类别({len(class_names)}) : {', '.join(class_names)}")
    print("\n类别计数（全部 / train / val）:")
    for c in class_names:
        print(f"  {c:>2}: {stats['class_counts'][c]:>4} / {stats['class_counts_train'][c]:>4} / {stats['class_counts_val'][c]:>4}")

    zero_train = [c for c in class_names if stats["class_counts_train"][c] == 0]
    if zero_train:
        print(f"\n[WARN] 以下类别在 train 中 0 框: {zero_train}")

    print(f"\n图像尺寸 : W {stats['image_size']['width_min']}–{stats['image_size']['width_max']}, "
          f"H {stats['image_size']['height_min']}–{stats['image_size']['height_max']}, "
          f"长宽比 {stats['image_size']['aspect_min']}–{stats['image_size']['aspect_max']}（中位 {stats['image_size']['aspect_median']}）")
    print(f"框尺寸   : 均值 {stats['box_size']['mean_wh']} px，中位 {stats['box_size']['median_wh']} px")
    print(f"文件落地 : 硬链接 {link_stats['hardlink']} / 复制 {link_stats['copy']}")
    print(f"\n统计已写入: {dst / 'stats.json'}")


if __name__ == "__main__":
    main()
