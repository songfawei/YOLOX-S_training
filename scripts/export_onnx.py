"""导出 ONNX + onnxruntime 数值一致性校验（开发文档 §4.5 / §9.10）。

导出：opset=12，dynamic axes = batch + H + W（一个模型吃任意 32 倍数尺寸）。
导出后自动用 640×640 / 1184×352 / 864×480 三档各验一次，max|Δ| < 1e-3 才算通过。

说明：导出的图输出**未解码**的 `(B, N, 5+nc)`（obj/cls 已过 sigmoid），
解码（网格偏移 + exp(wh)）在 `yoloxs/utils/boxes.py:decode_outputs` 里做，
`Predictor` 也走同一路径 —— 与官方 `decode_in_inference=False` 的口径一致。

用法：
    python scripts/export_onnx.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth
"""

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import load_config  # noqa: E402
from yoloxs.core import get_model, resolve_device  # noqa: E402
from yoloxs.utils.boxes import decode_outputs  # noqa: E402
from yoloxs.utils.checkpoint import PROJECT_ROOT, load_checkpoint  # noqa: E402

VERIFY_SIZES = [(640, 640), (352, 1184), (480, 864)]  # 正方 / 条带 / 16:9


def export(model, out_path):
    model.eval()
    model.head.decode_in_inference = False  # 导出解码前的原始输出（官方口径）
    dummy = torch.zeros(1, 3, 640, 640)

    kwargs = dict(
        opset_version=12,
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={
            "images": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 1: "num_anchors"},
        },
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # 新版 torch 的默认导出器，与旧版行为一致
    torch.onnx.export(model, dummy, str(out_path), **kwargs)
    model.head.decode_in_inference = True
    return out_path


def verify(onnx_path, model, strides):
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    results = []
    for h, w in VERIFY_SIZES:
        x = torch.rand(1, 3, h, w)

        model.head.decode_in_inference = True
        with torch.no_grad():
            ref = model(x).numpy()

        raw = sess.run(None, {in_name: x.numpy()})[0]
        got = decode_outputs(raw, (h, w), strides)

        diff = float(np.abs(got - ref).max())
        results.append((h, w, diff, tuple(raw.shape)))
        print(f"  {w}×{h:>4}  ORT out {tuple(raw.shape)}  max|Δ| = {diff:.3e}  {'PASS' if diff < 1e-3 else 'FAIL'}")
    return results


def main():
    ap = argparse.ArgumentParser(description="导出 ONNX（opset12 + 动态 H/W）并用 onnxruntime 校验")
    ap.add_argument("-f", "--config", default="configs/yolox_s_demo.yaml", help="配置文件路径")
    ap.add_argument("--ckpt", required=True, help="权重路径（.pth）")
    ap.add_argument("--out", default=None, help="输出 .onnx 路径，默认 workdirs/<exp>/model.onnx")
    ap.add_argument("--device", default="cpu", help="导出设备（建议 cpu，避免算子差异）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    nc = len(cfg["data"]["class_names"])
    strides = tuple((cfg.get("model") or {}).get("strides", (8, 16, 32)))

    model = get_model(cfg, num_classes=nc, device=str(device))
    state = load_checkpoint(args.ckpt, map_location="cpu")
    sd = state.get("ema") or state.get("model")
    if sd is None:
        raise KeyError(f"{args.ckpt} 中没有 ema / model 权重")
    model.load_state_dict(sd)
    model.eval()

    out = Path(args.out) if args.out else (
        PROJECT_ROOT / "workdirs" / str(cfg.get("exp_name", "exp")) / "model.onnx"
    )
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"导出 ONNX: {out}（nc={nc}, opset=12, dynamic H/W）")
    export(model, out)
    print(f"文件大小: {out.stat().st_size / 1e6:.1f} MB")

    print("\n一致性校验（torch 解码 vs ORT 原始输出 + numpy 解码）:")
    results = verify(out, model, strides)

    ok = all(d < 1e-3 for _, _, d, _ in results)
    print(f"\n结论: {'PASS' if ok else 'FAIL'}（阈值 max|Δ| < 1e-3，三档尺寸覆盖 dynamic axes）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
