"""把某次训练的输出渲染成单文件 `训练看板.html`（训练结束时 Trainer 会自动调用）。

用法：
    python scripts/make_report.py --exp yolox_s_demo
    python scripts/make_report.py --workdir workdirs/xxx --out 报告.html
    python scripts/make_report.py --all                 # 给 workdirs/ 下每个实验各生成一份
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.utils.checkpoint import PROJECT_ROOT  # noqa: E402
from yoloxs.utils.report import REPORT_NAME, build_static_report  # noqa: E402

WORKDIRS = PROJECT_ROOT / "workdirs"


def main():
    ap = argparse.ArgumentParser(description="生成单文件训练看板（离线可开）")
    ap.add_argument("--exp", default="", help="实验名，如 yolox_s_demo")
    ap.add_argument("--workdir", default="", help="直接指定目录（优先于 --exp）")
    ap.add_argument("--out", default=REPORT_NAME, help=f"输出文件名，默认 {REPORT_NAME}")
    ap.add_argument("--all", action="store_true", help="为 workdirs/ 下所有实验各生成一份")
    ap.add_argument("--log-lines", type=int, default=200, help="内联日志行数，默认 200")
    args = ap.parse_args()

    targets = []
    if args.workdir:
        targets = [Path(args.workdir) if Path(args.workdir).is_absolute() else PROJECT_ROOT / args.workdir]
    elif args.all:
        targets = sorted([d for d in WORKDIRS.iterdir() if d.is_dir()], key=lambda d: -d.stat().st_mtime)
    elif args.exp:
        targets = [WORKDIRS / args.exp]
    else:
        raise SystemExit("请给 --exp / --workdir / --all 之一")

    rc = 0
    for d in targets:
        if not (d / "metrics.jsonl").is_file() and not (d / "train.log").is_file():
            print(f"[skip] {d} 没有训练产物")
            rc = 1
            continue
        try:
            out = build_static_report(d, out_name=args.out, log_lines=args.log_lines)
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {d}: {type(e).__name__}: {e}")
            rc = 1
            continue
        print(f"[ok] {out}  ({out.stat().st_size / 1024:.1f} KB)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
