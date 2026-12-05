"""序列级评估：把检测框按 x 排序拼成字符串，与标注串比对。

为什么需要它：逐字符 mAP 高不代表"整串读对"。串级任务对插入/删除零容忍——
多一个框、少一个框，整串就报错。实测 300 轮某 ckpt：mAP50=0.801，但整串正确率只有 13.9%。

用法：
    python scripts/eval_sequence.py -f configs/TEST.yaml --ckpt workdirs/TEST/best_ckpt.pth
    python scripts/eval_sequence.py --ckpt workdirs/TEST/best_ckpt.pth --ann datasets/TEST/test.txt
    python scripts/eval_sequence.py --ckpt ... --conf 0.25,0.35,0.5 --out workdirs/TEST/seq_report.json

输出（每个 conf 一行）：
    整串正确率 = 完全一致的串 / 总串数
    CER        = 编辑距离总和 / 标注字符总数（插入/删除/替换各算 1）
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from yoloxs.config import load_config  # noqa: E402
from yoloxs.data.dataset import build_dataset  # noqa: E402
from yoloxs.engine.predictor import Predictor  # noqa: E402
from yoloxs.utils.image import imread_unicode  # noqa: E402


def levenshtein(a, b):
    """编辑距离（插入/删除/替换各计 1）。串长 ≤ 20，用最朴素的 DP 即可。"""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def gt_string(rec, names):
    """标注串：按框的 x 排序（从左到右）拼接类名。"""
    if not len(rec["boxes"]):
        return ""
    order = np.argsort(rec["boxes"][:, 0])
    return "".join(names[i] for i in rec["labels"][order])


def pred_string(pred, img, names, conf):
    boxes, _scores, clsis = pred.predict(img, conf_thre=conf)
    if not len(boxes):
        return ""
    order = np.argsort(boxes[:, 0])
    return "".join(names[c] for c in clsis[order])


def main():
    ap = argparse.ArgumentParser(description="串级评估：整串正确率 / CER / 编辑距离分布")
    ap.add_argument("-f", "--config", default="configs/TEST.yaml", help="配置文件路径")
    ap.add_argument("--ckpt", required=True, help="权重路径（.pth 或 .onnx）")
    ap.add_argument("--ann", default=None, help="评估清单，默认用配置里的 data.val_ann")
    ap.add_argument("--conf", default="0.25,0.35,0.5", help="置信度阈值，逗号分隔（默认 0.25,0.35,0.5）")
    ap.add_argument("--out", default=None, help="结果写入 json（默认与 ckpt 同目录 seq_report.json）")
    ap.add_argument("--show-errors", type=int, default=8, help="打印前 N 条错误样例，0=不打印")
    ap.add_argument("--device", default=None, help="覆盖 device（auto / cpu / cuda:0）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device
    ann = args.ann or cfg["data"]["val_ann"]
    names = list(cfg["data"]["class_names"])
    ds = build_dataset(ann, names, cfg, training=False, seed=int(cfg.get("seed", 0)))
    confs = [float(x) for x in str(args.conf).split(",") if x.strip()]

    pred = Predictor(cfg, ckpt=args.ckpt, device=cfg.get("device"))
    print(f"ckpt: {args.ckpt}\n清单: {ann}（{len(ds)} 张）")

    results, last_errors = [], []
    for conf in confs:
        exact, err_sum, char_sum = 0, 0, 0
        dist, errors, pos_hit, pos_tot = {}, [], {}, {}
        for rec in ds.annotations:
            img = imread_unicode(rec["img"])
            if img is None:
                raise FileNotFoundError(f"读图失败: {rec['img']}")
            g = gt_string(rec, names)
            p = pred_string(pred, img, names, conf)
            d = levenshtein(g, p)
            dist[d] = dist.get(d, 0) + 1
            exact += int(d == 0)
            err_sum += d
            char_sum += len(g)
            if d and len(errors) < max(args.show_errors, 1):
                errors.append({"gt": g, "pred": p, "dist": d})
            if len(g) == len(p):
                for i, (a, b) in enumerate(zip(g, p)):
                    pos_tot[i] = pos_tot.get(i, 0) + 1
                    pos_hit[i] = pos_hit.get(i, 0) + int(a == b)

        n = len(ds)
        res = {
            "conf": conf,
            "num_images": n,
            "exact": exact,
            "exact_rate": round(exact / max(n, 1), 4),
            "cer": round(err_sum / max(char_sum, 1), 4),
            "edit_dist_hist": {int(k): int(v) for k, v in sorted(dist.items())},
            "pos_accuracy": {
                int(k): round(pos_hit[k] / pos_tot[k], 4) for k in sorted(pos_tot) if pos_tot[k]
            },
        }
        results.append(res)
        last_errors = errors
        pos_txt = "  ".join(f"p{k} {100 * v:.0f}%" for k, v in sorted(res["pos_accuracy"].items()))
        print(
            f"\nconf={conf:.2f}  整串正确 {exact}/{n} = {100 * res['exact_rate']:.1f}%  "
            f"CER {100 * res['cer']:.2f}%  编辑距离 {res['edit_dist_hist']}"
        )
        if pos_txt:
            print(f"  同长逐位字符正确率（仅统计串长相等的样本）: {pos_txt}")

    if last_errors and args.show_errors:
        print("\n错误样例（标注 -> 预测）:")
        for e in last_errors:
            print(f"  {e['gt']:<12} -> {e['pred']:<12} (edit {e['dist']})")

    out = Path(args.out) if args.out else Path(args.ckpt).with_name("seq_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"ckpt": str(args.ckpt), "ann": str(ann), "classes": names, "results": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n结果已写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
