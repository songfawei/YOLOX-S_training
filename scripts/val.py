"""验证入口（开发文档 §7.2 步骤 6）：加载 ckpt → mAP 报告。

用法：
    python scripts/val.py -f configs/TEST.yaml --ckpt workdirs/TEST/best_ckpt.pth
    python scripts/val.py -f configs/TEST.yaml --ckpt workdirs/TEST/best_ckpt.pth --ann datasets/TEST/test.txt
    python scripts/val.py ... --max-dets 100          # 与 pycocotools 对账时用 100
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import load_config  # noqa: E402
from yoloxs.core import get_model, resolve_device  # noqa: E402
from yoloxs.data.build import build_datasets  # noqa: E402
from yoloxs.engine import evaluate, format_report  # noqa: E402
from yoloxs.utils.checkpoint import PROJECT_ROOT, load_checkpoint  # noqa: E402

# 推理/评估应使用 EMA 权重；model_for_infer 就是它的别名，兼容旧 ckpt
_WEIGHT_KEYS = ("model_for_infer", "ema", "model")


def pick_weights(state, ckpt_path=""):
    """按 model_for_infer → ema → model 的顺序取权重，返回 (字段名, state_dict)。"""
    for key in _WEIGHT_KEYS:
        sd = state.get(key)
        if isinstance(sd, dict) and sd:
            return key, sd
    raise KeyError(f"{ckpt_path} 中既没有 model_for_infer / ema，也没有 model 权重")


def main():
    ap = argparse.ArgumentParser(description="用指定 ckpt 在验证集上算 mAP（与训练末尾评估同一路径）")
    ap.add_argument("-f", "--config", default="configs/TEST.yaml", help="配置文件路径")
    ap.add_argument("--ckpt", required=True, help="权重路径（.pth）")
    ap.add_argument("--device", default=None, help="覆盖 device（auto / cpu / cuda:0）")
    ap.add_argument("--ann", default=None, help="改用别的清单评估（如 datasets/TEST/test.txt）；默认用配置的 val_ann")
    ap.add_argument("--out", default=None, help="报告输出路径；默认按 val/test 写入 workdirs/<exp>/")
    ap.add_argument(
        "--max-dets",
        type=int,
        default=None,
        help="每图每类保留的最大检测数（默认取 test.max_dets=500；与 pycocotools 对账时用 100）",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device
    tag = "val"
    if args.ann:
        cfg["data"]["val_ann"] = args.ann
        tag = "test" if Path(args.ann).name.startswith("test") else "val"

    device = resolve_device(cfg.get("device", "auto"))
    _, val_ds = build_datasets(cfg)
    nc = len(cfg["data"]["class_names"])

    model = get_model(cfg, num_classes=nc, device=str(device))
    state = load_checkpoint(args.ckpt, map_location=str(device))
    used, sd = pick_weights(state, args.ckpt)
    model.load_state_dict(sd)
    model.eval()
    msg = f"权重: {args.ckpt}（使用 {used}）| 类别数 {nc} | {tag} {len(val_ds)} 张"
    if "ema" in used:
        n = state.get("ema_num_updates")
        msg += f" | EMA 更新次数 {n}" if n is not None else ""
    print(msg)

    report = evaluate(cfg, model, val_ds, max_dets=args.max_dets)
    report["split"] = tag
    report["weights"] = used
    print("\n" + format_report(report))

    out = Path(args.out) if args.out else (
        PROJECT_ROOT / "workdirs" / str(cfg.get("exp_name", "exp")) / f"{tag}_report.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入: {out}")
    print("逐类 AP 之外，串级任务建议再跑一次： python scripts/eval_sequence.py --ckpt " + str(args.ckpt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
