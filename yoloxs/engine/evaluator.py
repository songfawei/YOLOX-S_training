"""验证：val 集推理 → mAP 报告（开发文档 §4.4）。

固定 `val_batch_size=1` + 逐图动态尺寸（§4.6.4），与训练末尾的评估、`val.py` 复算
走完全相同的代码路径，§9.6 的「同一 ckpt mAP 一致」才有依据。
"""

import time

import numpy as np
import torch

from ..data.build import make_shapes, make_val_loader
from ..utils.boxes import postprocess
from ..utils.image import restore_boxes
from ..utils.metric import DetEvaluator

__all__ = ["evaluate", "evaluate_loss", "format_report"]


def evaluate(cfg, model, val_ds, logger=None, max_dets=None, conf_thre=0.001, nms_thre=None):
    """跑一遍 val 集，返回报告 dict（含 mAP50 / mAP50-95 / 每类 AP / P / R）。"""
    test_cfg = cfg.get("test", {})
    if nms_thre is None:
        nms_thre = float(test_cfg.get("nms_thre", 0.45))
    if max_dets is None:
        max_dets = int(test_cfg.get("max_dets", 500))

    num_classes = len(cfg["data"]["class_names"])
    device = next(model.parameters()).device

    # 每次评估重建形状表：逐图动态（jitter=1.0）
    shapes = make_shapes(val_ds)
    loader, _ = make_val_loader(cfg, val_ds, shapes)

    gt_map = {
        str(rec["img"]): (rec["boxes"], rec["labels"]) for rec in val_ds.annotations
    }

    ev = DetEvaluator(num_classes=num_classes, max_dets=max_dets)

    was_training = model.training
    model.eval()
    t0 = time.time()

    with torch.no_grad():
        for images, _targets, metas in loader:
            outputs = model(images.to(device))
            batch_dets = postprocess(outputs.float().cpu(), num_classes, conf_thre, nms_thre, False)

            for det, meta in zip(batch_dets, metas):
                gt_boxes, gt_labels = gt_map[meta["image_path"]]
                gts = (
                    np.concatenate([gt_labels[:, None].astype(np.float32), gt_boxes], 1)
                    if len(gt_boxes)
                    else np.zeros((0, 5), np.float32)
                )

                if det is None or len(det) == 0:
                    preds = np.zeros((0, 7), np.float32)
                else:
                    d = det.numpy()
                    boxes = restore_boxes(d[:, :4], meta["scale"], meta["pad"])
                    h, w = meta["ori_hw"]
                    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, w - 1)
                    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h - 1)
                    # 列布局必须与 postprocess 一致：[x1,y1,x2,y2,score,cls_conf,cls]
                    # DetEvaluator 用第 6 列取类别；这里若把 cls 挤到第 5 列、第 6 列填 0，
                    # 所有检测都会被当成类 0 评估（mAP 全错）。
                    preds = np.concatenate([boxes, d[:, 4:7]], 1)

                ev.add(preds, gts)

    report = ev.compute(cfg["data"]["class_names"])
    report["conf_thre"] = float(conf_thre)
    report["nms_thre"] = float(nms_thre)
    report["seconds"] = round(time.time() - t0, 2)

    if was_training:
        model.train()

    if logger is not None:
        logger.info(
            f"eval: mAP50={_fmt(report['mAP50'])} mAP50-95={_fmt(report['mAP50_95'])} "
            f"P={_fmt(report['precision'])} R={_fmt(report['recall'])} "
            f"({report['num_images']} 图, maxDets={max_dets}, {report['seconds']}s)"
        )
    return report


def _fmt(v):
    return "  null" if v is None else f"{v:.4f}"


def evaluate_loss(cfg, model, criterion, val_ds, logger=None):
    """在 val 上算一遍检测损失，用于区分"欠拟合 / 饱和 / 过拟合"。

    YOLOX 的损失只能在**训练态输出**（4 元组）上计算；但 BN 必须用 running stats，
    否则 batch=1 时 train 态 BN 的方差无意义。这里临时把 BN 切到 eval 再原样恢复。
    损失按 `sum(loss * num_fg) / sum(num_fg)` 聚合（与训练里 `sum/num_fg` 的口径一致）。
    """
    device = next(model.parameters()).device
    shapes = make_shapes(val_ds)
    loader, _ = make_val_loader(cfg, val_ds, shapes)

    bn_mods = [(m, m.training) for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    was_training = model.training
    model.train()
    for m, _ in bn_mods:
        m.eval()

    tot = {"total": 0.0, "iou": 0.0, "obj": 0.0, "cls": 0.0}
    n_fg = 0.0
    t0 = time.time()
    try:
        with torch.no_grad():
            for images, targets, _metas in loader:
                pred = model(images.to(device))
                losses = criterion(pred, targets.to(device))
                fg = float(losses["num_fg"])
                if fg <= 0:
                    continue
                for k in tot:
                    tot[k] += float(losses[k]) * fg
                n_fg += fg
    finally:
        for m, was in bn_mods:
            m.train(was)
        if was_training:
            model.train()

    d = max(n_fg, 1.0)
    out = {k: round(v / d, 4) for k, v in tot.items()}
    out["num_fg"] = n_fg
    out["seconds"] = round(time.time() - t0, 2)
    if logger is not None:
        logger.info(
            "val loss %.4f (iou %.3f obj %.3f cls %.3f) | %.1fs"
            % (out["total"], out["iou"], out["obj"], out["cls"], out["seconds"])
        )
    return out


def format_report(report, class_names=None):
    """把报告整理成可读的表格文本（val.py 打印用）。"""
    lines = []
    conf_at = report.get("conf_at_best_f1")
    conf_txt = "null" if conf_at is None else f"{conf_at:.2f}"
    lines.append(
        f"mAP@0.5      : {_fmt(report['mAP50'])}\n"
        f"mAP@0.5:0.95 : {_fmt(report['mAP50_95'])}\n"
        f"Precision    : {_fmt(report['precision'])}  (conf={conf_txt})\n"
        f"Recall       : {_fmt(report['recall'])}\n"
        f"F1           : {_fmt(report['f1'])}\n"
        f"图像数       : {report['num_images']}   maxDets={report['max_dets']}   "
        f"conf_thre={report['conf_thre']}"
    )
    lines.append("")
    lines.append(f"{'类别':>6} {'GT 框数':>8} {'AP@0.5':>9} {'AP@0.5:0.95':>12}")
    per_class = report["per_class"]
    for name, item in per_class.items():
        lines.append(
            f"{name:>6} {item['num_gt']:>8} {_fmt(item['AP50']):>9} {_fmt(item['AP']):>12}"
        )
    if report.get("zero_gt_classes"):
        lines.append(f"\n0 GT 类别（AP 记 null，不计入 mAP 分母）: {', '.join(report['zero_gt_classes'])}")
    return "\n".join(lines)
