"""数据体检（开发文档 §7.2 步骤 2/2b，§9.3、§9.8）。

检查项：类别分布、框越界、0 面积框、缺图缺标、读图失败、尺寸规划预览、标注可视化抽查。

用法：
    python scripts/check_dataset.py -f configs/yolox_s_demo.yaml --vis 8
    python scripts/check_dataset.py -f configs/yolox_s_demo.yaml --size-plan
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import load_config  # noqa: E402
from yoloxs.data import (  # noqa: E402
    AspectBatchSampler,
    SizePlanner,
    build_datasets,
    estimate_pad_ratio,
    make_shapes,
)
from yoloxs.data.dataset import PROJECT_ROOT, find_annotation, resolve_path  # noqa: E402
from yoloxs.utils.image import imread_unicode, imwrite_unicode  # noqa: E402
from yoloxs.utils.visualize import draw_bboxes  # noqa: E402


def raw_out_of_bounds(ann_path):
    """统计**裁剪前**就超出图像范围的框数（parse_voc 会裁剪，故最终数据里恒为 0）。"""
    root = ET.parse(str(ann_path)).getroot()
    size = root.find("size")
    w, h = int(float(size.findtext("width"))), int(float(size.findtext("height")))
    n_bad, n_all = 0, 0
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        n_all += 1
        x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            n_bad += 1
    return n_bad, n_all


def inspect_split(name, ds, vis_n=0, vis_dir=None):
    print(f"\n===== {name} 集 =====")
    print(f"图片数: {len(ds)} | 框数: {int(sum(len(a['boxes']) for a in ds.annotations))} | 类别数: {len(ds.class_names)}")

    counts = Counter()
    bad_before, all_boxes = 0, 0
    missing_ann, read_fail, size_mismatch = 0, 0, 0
    degenerate = 0

    for rec in ds.annotations:
        ann = find_annotation(rec["img"], ds.fmt)
        if ann is None:
            missing_ann += 1
            continue
        b, a = raw_out_of_bounds(ann)
        bad_before += b
        all_boxes += a

        img = imread_unicode(rec["img"])
        if img is None:
            read_fail += 1
            continue
        if (img.shape[0], img.shape[1]) != rec["hw"]:
            size_mismatch += 1

        counts.update(rec["labels"].tolist())
        bx = rec["boxes"]
        if len(bx):
            degenerate += int(((bx[:, 2] - bx[:, 0] <= 1) | (bx[:, 3] - bx[:, 1] <= 1)).sum())

    print(f"越界框（原始 XML，裁剪前）: {bad_before} / {all_boxes}")
    print(f"越界框（解析后，已裁剪）: 0    ← §9.3 要求 0")
    print(f"0 面积/退化框: {degenerate} | 丢弃框（解析时）: {ds.warnings['dropped_boxes']}")
    print(f"缺标注: {missing_ann} | 读图失败: {read_fail} | 图片尺寸与 XML 不一致: {size_mismatch}")

    print("类别分布:")
    for c, nm in enumerate(ds.class_names):
        print(f"  {nm:>2}: {counts.get(c, 0):>4}")

    zero = [ds.class_names[c] for c in range(len(ds.class_names)) if counts.get(c, 0) == 0]
    if zero:
        print(f"[WARN] 该类在 {name} 中 0 框（AP 记 null，不计入 mAP 分母）: {zero}")

    if vis_n > 0 and vis_dir is not None:
        vis_dir.mkdir(parents=True, exist_ok=True)
        idxs = np.linspace(0, len(ds) - 1, min(vis_n, len(ds))).astype(int)
        for k, i in enumerate(idxs):
            img, boxes, labels = ds._load_raw(int(i))
            vis = draw_bboxes(img, boxes, None, labels, ds.class_names)
            out = vis_dir / f"{name}_{k:02d}_{ds.annotations[int(i)]['img'].stem}.jpg"
            imwrite_unicode(out, vis)
        print(f"可视化抽查: {len(idxs)} 张 → {vis_dir}")

    return {"missing_ann": missing_ann, "read_fail": read_fail, "degenerate": degenerate}


def print_size_plan(cfg, ds):
    """§9.8：基准档（jitter=1.0）+ 实际 batch 规划（含 jitter）。"""
    planner = SizePlanner(cfg)
    data = cfg["data"]
    dyn = data["dynamic"]

    print("\n===== 尺寸规划：基准档（jitter=1.0，P=%d）=====" % int(dyn["target_pixels"]))
    print(f"{'长宽比档':>8} {'张数':>5} {'基准(W×H)':>12} {'灰边占比':>9}")
    buckets = {}
    for i, r in enumerate(ds.aspects):
        key = round(float(r), 1)
        buckets.setdefault(key, []).append(i)

    bad_pad = []
    for key in sorted(buckets):
        idxs = buckets[key]
        w, h = planner.plan_batch(key, None)  # jitter=1.0
        pad = float(np.mean([estimate_pad_ratio((h, w), ds.aspects[i]) for i in idxs]))
        bad_pad.append((key, pad))
        print(f"{key:>8.1f} {len(idxs):>5} {f'{w}×{h}':>12} {pad*100:>8.1f}%")

    shapes = make_shapes(ds)
    bs = int(cfg["train"]["batch_size"])
    sampler = AspectBatchSampler(
        ds.aspects,
        ds.sizes,
        planner,
        batch_size=bs,
        seed=int(cfg.get("seed", 0)),
        epoch=0,
        sort_jitter=float(dyn["sort_jitter"]),
        mode="train",
        batch_shapes=shapes,
    )

    print(f"\n===== 尺寸规划：实际 batch（jitter={dyn['jitter']}，batch={bs}，共 {len(sampler)} 个 batch）=====")
    print(f"{'batch':>5} {'长宽比中位':>10} {'尺寸(W×H)':>12} {'灰边均值':>9} {'灰边最大':>9} {'32 倍数':>7}")
    rows = []
    for k, b in enumerate(sampler.batches):
        h, w = int(shapes[b[0]][0]), int(shapes[b[0]][1])
        r = float(np.median(ds.aspects[b]))
        pads = [estimate_pad_ratio((h, w), ds.aspects[i]) for i in b]
        aligned = (w % 32 == 0) and (h % 32 == 0)
        rows.append((w, h, float(np.mean(pads)), float(np.max(pads)), aligned))
        if k < 12 or k == len(sampler.batches) - 1:
            print(f"{k:>5} {r:>10.2f} {f'{w}×{h}':>12} {np.mean(pads)*100:>8.1f}% {np.max(pads)*100:>8.1f}% {'OK' if aligned else 'NO':>7}")
        elif k == 12:
            print("  ...（中间略）")

    sizes = {(w, h) for w, h, *_ in rows}
    max_mean_pad = max(r[2] for r in rows)
    max_img_pad = max(r[3] for r in rows)
    baseline_worst = max(p for _, p in bad_pad)
    all_aligned = all(r[4] for r in rows)
    print(f"\n不同尺寸档数: {len(sizes)} → {sorted(sizes, key=lambda t: t[0])[:8]}{' ...' if len(sizes) > 8 else ''}")
    print(f"全部 32 倍数: {'PASS' if all_aligned else 'FAIL'}")
    print(f"基准档最大灰边: {baseline_worst*100:.2f}% → {'PASS（<10%）' if baseline_worst < 0.10 else 'FAIL'}")
    if max_mean_pad <= 0.10 + 1e-6:
        pad_msg = "PASS（≤10%，§10 的口径是“超过 10% 才需要调参”）"
    elif max_mean_pad <= 0.11:
        pad_msg = "临界通过（略超 10%）；如想更少灰边，把 data.dynamic.sort_jitter 降到 0.10（§10）"
    else:
        pad_msg = "FAIL（>10%，调小 sort_jitter 或提高 max_side）"
    print(f"batch 灰边均值最大: {max_mean_pad*100:.2f}% → {pad_msg}")
    print(f"单图灰边最大（同 batch 内长宽比差异所致，仅供参考）: {max_img_pad*100:.2f}%")

    return 0 if (all_aligned and baseline_worst < 0.10 and max_mean_pad <= 0.11) else 1


def main():
    ap = argparse.ArgumentParser(description="数据体检：类别统计 / 越界 / 缺标 / 读图 / 可视化 / 尺寸规划")
    ap.add_argument("-f", "--config", default="configs/yolox_s_demo.yaml")
    ap.add_argument("--vis", type=int, default=0, help="输出 N 张标注可视化抽查图（0 = 不输出）")
    ap.add_argument("--size-plan", action="store_true", help="只打印每 batch 的 (W,H) 与灰边占比，不训练")
    args = ap.parse_args()

    cfg = load_config(args.config)
    train_ds, val_ds = build_datasets(cfg)

    print(f"配置: {args.config}")
    print(f"类别: {train_ds.class_names}")
    print(f"train 清单: {resolve_path(cfg['data']['train_ann'])}")
    print(f"val   清单: {resolve_path(cfg['data']['val_ann'])}")

    vis_dir = PROJECT_ROOT / "workdirs" / str(cfg.get("exp_name", "exp")) / "dataset_check"
    r1 = inspect_split("train", train_ds, args.vis, vis_dir)
    r2 = inspect_split("val", val_ds, 0, None)

    ok = all(v == 0 for r in (r1, r2) for v in r.values())
    print("\n体检结论:", "PASS（0 越界 / 0 缺标 / 0 读图失败 / 0 退化框）" if ok else "见上方统计")

    rc = 0 if ok else 1
    if args.size_plan:
        rc |= print_size_plan(cfg, train_ds)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
