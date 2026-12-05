"""M1 验收脚本：模型前向 shape 与参数量（开发文档 §8 M1）。

用法（Git Bash，仓库根目录）：
    $PY scripts/check_model.py -f configs/yolox_s_demo.yaml
    $PY scripts/check_model.py -f configs/my.yaml --sizes 352x1184,640x640
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import load_config  # noqa: E402
from yoloxs.core import get_model  # noqa: E402

# §8 M1 要求的三档：长条 / 正方 / 16:9
DEFAULT_SIZES = [(352, 1184), (640, 640), (480, 864)]


def parse_sizes(text):
    out = []
    for item in text.split(","):
        h, w = item.lower().split("x")
        out.append((int(h), int(w)))
    return out


def check_one(model, num_classes, h, w):
    model.eval()
    x = torch.zeros(1, 3, h, w)

    with torch.no_grad():
        decoded = model(x)

    # 逐层原始输出：关掉解码，拿到 (B, sum(h*w), 5+nc)
    model.head.decode_in_inference = False
    with torch.no_grad():
        raw = model.head(model.backbone(x))
    model.head.decode_in_inference = True

    ch = 5 + num_classes
    expect_levels = [(h // 32, w // 32), (h // 16, w // 16), (h // 8, w // 8)]
    ok = tuple(decoded.shape) == (1, sum(a * b for a, b in expect_levels), ch)
    ok = ok and tuple(raw.shape) == (1, sum(a * b for a, b in expect_levels), ch)

    offset = 0
    detail = []
    for (eh, ew) in expect_levels:
        n = eh * ew
        seg = raw[:, offset:offset + n, :]  # (1, h*w, 5+nc)
        off_ok = tuple(seg.shape) == (1, n, ch)
        # 展平后重排回特征图，确认通道数/长宽与 stride 一致
        feat = seg.permute(0, 2, 1).reshape(1, ch, eh, ew)
        detail.append((tuple(feat.shape), off_ok))
        ok = ok and off_ok
        offset += n

    return ok, tuple(decoded.shape), detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--config", default="configs/yolox_s_demo.yaml")
    ap.add_argument("--sizes", default=None, help="形如 352x1184,640x640，覆盖默认三档")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sizes = parse_sizes(args.sizes) if args.sizes else DEFAULT_SIZES

    model = get_model(cfg)
    nc = len(cfg["data"]["class_names"] or [])
    n_param = sum(p.numel() for p in model.parameters())
    print(f"config      : {args.config}")
    print(f"num_classes : {nc}")
    print(f"size_mode   : {cfg['data']['size_mode']}")
    print(f"params      : {n_param} ({n_param / 1e6:.3f}M)")

    all_ok = True
    for h, w in sizes:
        ok, dec, detail = check_one(model, nc, h, w)
        all_ok = all_ok and ok
        print(f"\ninput {h}x{w}  ->  decoded {dec}")
        for feat, seg_ok in detail:
            print(f"  per-level {feat}")
        print(f"  {'PASS' if ok else 'FAIL'}")

    print("\nM1 结果:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
