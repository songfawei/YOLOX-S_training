"""训练入口（开发文档 §7.2 步骤 3/4/5）。

用法：
    python scripts/train.py -f configs/yolox_s_demo.yaml
    python scripts/train.py -f configs/yolox_s_demo.yaml --epochs 200          # 临时改总轮数
    python scripts/train.py -f configs/yolox_s_demo.yaml --max-iters 20 --exp-name smoke
    python scripts/train.py -f configs/yolox_s_demo.yaml --resume workdirs/yolox_s_demo/last_ckpt.pth
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import load_config  # noqa: E402
from yoloxs.engine import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="YOLOX-s 训练（配置驱动，CLI 只做少量覆盖）")
    ap.add_argument("-f", "--config", default="configs/yolox_s_demo.yaml", help="配置文件路径")
    ap.add_argument("--exp-name", default=None, help="覆盖 exp_name，输出到 workdirs/<exp-name>/")
    ap.add_argument("--max-iters", type=int, default=None, help="截断总迭代（冒烟用），不改变 epoch 语义")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖 train.epochs（总训练轮数），不改配置文件也能调")
    ap.add_argument("--resume", default=None, help="从 ckpt 续训，恢复 optimizer / EMA / epoch / lr 状态")
    ap.add_argument("--device", default=None, help="覆盖 device（auto / cpu / cuda:0）")
    ap.add_argument("--no-dashboard", action="store_true", help="不自动启动实时看板（默认随训练自动启动）")
    ap.add_argument("--dashboard-port", type=int, default=None, help="实时看板端口，默认取配置 train.dashboard_port（8080），被占用自动顺延")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device
    if args.epochs is not None:
        if args.epochs <= 0:
            raise SystemExit(f"--epochs 必须为正整数，当前 {args.epochs}")
        cfg.setdefault("train", {})["epochs"] = int(args.epochs)
    if args.no_dashboard:
        cfg.setdefault("train", {})["dashboard"] = False
    if args.dashboard_port:
        cfg.setdefault("train", {})["dashboard_port"] = int(args.dashboard_port)
    if args.exp_name:
        cfg["exp_name"] = args.exp_name
    elif args.resume:
        # 续训默认回到 ckpt 所在实验目录，避免把 A 实验的权重写进 B 实验的 workdir
        ckpt_dir = Path(args.resume).resolve().parent
        if ckpt_dir.parent.name == "workdirs":
            cfg["exp_name"] = ckpt_dir.name

    trainer = Trainer(cfg, exp_name=args.exp_name)
    summary = trainer.train(max_iters=args.max_iters, resume=args.resume)
    print(f"\n输出目录: {summary['workdir']}")
    if trainer.static_report:
        print(f"静态看板: {trainer.static_report}（单文件，双击即可打开）")
    if summary.get("report"):
        r = summary["report"]
        print(f"最后评估: mAP50={r['mAP50']} mAP50-95={r['mAP50_95']}")


if __name__ == "__main__":
    main()
