"""单图推理（开发文档 §7.2 步骤 7）。

用法：
    python scripts/infer.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth \
        --source "测试图片/20261104002937_222064_7_6927629000.jpg"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import load_config  # noqa: E402
from yoloxs.engine import Predictor  # noqa: E402
from yoloxs.utils.checkpoint import PROJECT_ROOT  # noqa: E402
from yoloxs.utils.image import imwrite_unicode  # noqa: E402
from yoloxs.utils.visualize import draw_bboxes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="单图推理：输出带框图 + 控制台检测列表")
    ap.add_argument("-f", "--config", default="configs/yolox_s_demo.yaml", help="配置文件路径")
    ap.add_argument("--ckpt", required=True, help="权重路径（.pth 或 .onnx）")
    ap.add_argument("--source", required=True, help="单图路径")
    ap.add_argument("--out", default=None, help="输出图片路径，默认 workdirs/<exp>/pred_single/<name>.jpg")
    ap.add_argument("--device", default=None, help="覆盖 device（auto / cpu / cuda:0）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device

    src = Path(args.source)
    src = src if src.is_absolute() else PROJECT_ROOT / src
    if not src.is_file():
        raise SystemExit(f"图片不存在: {src}")

    predictor = Predictor(cfg, ckpt=args.ckpt, device=args.device)
    (boxes, scores, cls_ids), img = predictor.predict_path(src)

    names = predictor.class_names
    h, w = predictor.last_net_hw
    print(f"图片: {src.name}  尺寸: {img.shape[1]}×{img.shape[0]}")
    print(
        f"输入(net): {w}×{h}  scale={predictor.last_scale:.4f}  pad={predictor.last_pad}"
        f"  （逐图动态，§4.6.4）"
    )
    print(f"检测到 {len(boxes)} 个目标（conf>={predictor.conf_thre}, nms={predictor.nms_thre}）")
    for (x1, y1, x2, y2), s, c in zip(boxes, scores, cls_ids):
        print(f"  {names[int(c)]:>2}  {s:.3f}  [{x1:7.1f}, {y1:7.1f}, {x2:7.1f}, {y2:7.1f}]  w={x2-x1:.0f} h={y2-y1:.0f}")

    vis = draw_bboxes(img, boxes, scores, cls_ids, names)
    out = Path(args.out) if args.out else (
        PROJECT_ROOT / "workdirs" / str(cfg.get("exp_name", "exp")) / "pred_single" / f"{src.stem}.jpg"
    )
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    imwrite_unicode(out, vis)
    print(f"\n结果图: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
