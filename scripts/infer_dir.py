"""批量目录推理（开发文档 §7.2 步骤 8）：vis/*.jpg + detections.csv。

用法：
    python scripts/infer_dir.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth \
        --source datasets/demo/images/val --out workdirs/yolox_s_demo/pred_val
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import load_config  # noqa: E402
from yoloxs.data.dataset import IMG_EXTS  # noqa: E402
from yoloxs.engine import Predictor  # noqa: E402
from yoloxs.utils.checkpoint import PROJECT_ROOT  # noqa: E402
from yoloxs.utils.image import imread_unicode, imwrite_unicode  # noqa: E402
from yoloxs.utils.visualize import draw_bboxes  # noqa: E402


def collect(src, recursive):
    if src.is_file():
        return [src]
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in src.glob(pattern) if p.suffix.lower() in IMG_EXTS)


def main():
    ap = argparse.ArgumentParser(description="批量目录推理：标注图 + detections.csv")
    ap.add_argument("-f", "--config", default="configs/yolox_s_demo.yaml", help="配置文件路径")
    ap.add_argument("--ckpt", required=True, help="权重路径（.pth 或 .onnx）")
    ap.add_argument("--source", required=True, help="图片目录（或单图）")
    ap.add_argument("--out", default=None, help="输出目录，默认 workdirs/<exp>/pred_dir")
    ap.add_argument("--recursive", action="store_true", help="递归遍历子目录")
    ap.add_argument("--device", default=None, help="覆盖 device（auto / cpu / cuda:0）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device

    src = Path(args.source)
    src = src if src.is_absolute() else PROJECT_ROOT / src
    if not src.exists():
        raise SystemExit(f"输入不存在: {src}")

    files = collect(src, args.recursive)
    if not files:
        raise SystemExit(f"目录下没有图片: {src}")

    out_dir = Path(args.out) if args.out else (PROJECT_ROOT / "workdirs" / str(cfg.get("exp_name", "exp")) / "pred_dir")
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    vis_dir = out_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "detections.csv"

    predictor = Predictor(cfg, ckpt=args.ckpt, device=args.device)
    names = predictor.class_names

    t0 = time.time()
    n_det, rows = 0, []
    for i, f in enumerate(files, 1):
        img = imread_unicode(f)
        if img is None:
            print(f"[WARN] 读图失败，跳过: {f}")
            continue
        boxes, scores, cls_ids = predictor.predict(img)
        n_det += len(boxes)

        vis = draw_bboxes(img, boxes, scores, cls_ids, names)
        imwrite_unicode(vis_dir / f"{f.stem}.jpg", vis)

        for (x1, y1, x2, y2), s, c in zip(boxes, scores, cls_ids):
            rows.append([f.name, f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}", f"{s:.4f}", int(c), names[int(c)]])

        if i % 10 == 0 or i == len(files):
            print(f"\r进度 {i}/{len(files)}  累计检测 {n_det}", end="", flush=True)

    print()
    with csv_path.open("w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["image", "x1", "y1", "x2", "y2", "score", "class_id", "class_name"])
        w.writerows(rows)

    print(f"图片 {len(files)} 张 | 检测 {len(rows)} 行 | 用时 {time.time() - t0:.1f}s")
    print(f"标注图: {vis_dir}")
    print(f"CSV   : {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
