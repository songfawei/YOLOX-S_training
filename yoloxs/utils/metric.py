"""纯 numpy mAP（开发文档 §4.4）——不依赖 pycocotools。

要点（与 §4.4 逐条对应）：
- 每图每类先按分数降序取前 `max_dets`；
- **AP 必须先全局排序**：把 val 集所有检测按 score 全局降序累加 TP/FP，而不是逐图算 AP 再平均；
- 101 点召回插值（COCO 口径）；
- 0 GT 类 AP 记 None、不计入分母，并在 `zero_gt_classes` 单列。
"""

import numpy as np

__all__ = ["DetEvaluator", "iou_1xN"]


def iou_1xN(box, boxes):
    """单框 (4,) 与 (N,4) 的 IoU，xyxy 口径。返回 (N,)。"""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float32)
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_a = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / (area_a + area_b - inter + 1e-16)


def _ap_101(rec, prec):
    """101 点召回插值 AP（COCO 口径）。"""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    xs = np.linspace(0, 1, 101)
    inds = np.searchsorted(mrec, xs, side="left")
    return float(np.mean(mpre[inds]))


class DetEvaluator:
    """累积 val 集检测结果，最后一次性算 mAP / 每类 AP / P / R。

    用法：
        ev = DetEvaluator(num_classes=16, max_dets=500)
        for img, gt in ...:
            ev.add(preds_ori, gt_boxes_ori)
        report = ev.compute(class_names)
    """

    def __init__(self, num_classes, max_dets=500, iou_thresholds=None):
        self.num_classes = int(num_classes)
        self.max_dets = int(max_dets)
        self.iou_thresholds = (
            np.arange(0.5, 1.0, 0.05) if iou_thresholds is None else np.asarray(iou_thresholds, dtype=np.float64)
        )

        self._dets = [[] for _ in range(self.num_classes)]  # (score, img_idx, box)
        self._gts = [dict() for _ in range(self.num_classes)]  # img_idx -> (M,4)
        self._n_gt = np.zeros(self.num_classes, dtype=np.int64)
        self._img_count = 0

    # ------------------------------------------------------------------ 累积
    def add(self, preds, gts):
        """preds: (N,7) [x1,y1,x2,y2,score,cls_conf,cls]（与 postprocess 列布局一致），
        gts: (M,5) [cls,x1,y1,x2,y2]（均为原图尺度）。"""
        img_idx = self._img_count
        self._img_count += 1

        preds = np.asarray(preds, dtype=np.float32).reshape(-1, 7)
        gts = np.asarray(gts, dtype=np.float32).reshape(-1, 5)

        for c in range(self.num_classes):
            g = gts[gts[:, 0].astype(np.int64) == c][:, 1:5]
            if len(g):
                self._gts[c][img_idx] = g
                self._n_gt[c] += len(g)

            p = preds[preds[:, 6].astype(np.int64) == c]
            if len(p) == 0:
                continue
            order = np.argsort(-p[:, 4], kind="stable")[: self.max_dets]
            for box, score in zip(p[order, :4], p[order, 4]):
                self._dets[c].append((float(score), img_idx, box))

    # ------------------------------------------------------------------ 匹配
    def _match_class(self, c, thr):
        """单类单 IoU 阈值匹配，返回 (scores, tp, fp) —— 已按 score 全局降序。"""
        dets = self._dets[c]
        if not dets:
            return np.zeros(0), np.zeros(0), np.zeros(0)

        scores = np.array([d[0] for d in dets], dtype=np.float32)
        order = np.argsort(-scores, kind="stable")

        used = {img: np.zeros(len(v), dtype=bool) for img, v in self._gts[c].items()}
        tp = np.zeros(len(dets), dtype=np.float32)
        fp = np.zeros(len(dets), dtype=np.float32)

        for rank, i in enumerate(order):
            _, img_idx, box = dets[i]
            g = self._gts[c].get(img_idx)
            if g is None or len(g) == 0:
                fp[rank] = 1.0
                continue
            ious = iou_1xN(box, g)
            ious[used[img_idx]] = -1.0
            j = int(np.argmax(ious))
            if ious[j] >= thr:
                tp[rank] = 1.0
                used[img_idx][j] = True
            else:
                fp[rank] = 1.0

        return scores[order], tp, fp

    # ------------------------------------------------------------------ 汇总
    def compute(self, class_names=None):
        names = list(class_names) if class_names is not None else [str(i) for i in range(self.num_classes)]

        per_class = {}
        ap50_list, ap_list = [], []
        zero_gt = []

        # P/R/F1：在 IoU=0.5 上按置信度扫描（步长 0.05）
        all_scores, all_tp, all_fp = [], [], []

        for c in range(self.num_classes):
            n_gt = int(self._n_gt[c])
            if n_gt == 0:
                per_class[names[c]] = {"AP50": None, "AP": None, "num_gt": 0}
                zero_gt.append(names[c])
                continue

            aps = []
            ap50 = None
            for k, thr in enumerate(self.iou_thresholds):
                scores, tp, fp = self._match_class(c, float(thr))
                if len(scores) == 0:
                    aps.append(0.0)
                    if k == 0:
                        ap50 = 0.0
                    continue
                tp_c = np.cumsum(tp)
                fp_c = np.cumsum(fp)
                rec = tp_c / max(n_gt, 1)
                prec = tp_c / np.maximum(tp_c + fp_c, 1e-16)
                ap = _ap_101(rec, prec)
                aps.append(ap)
                if k == 0:
                    ap50 = ap
                    all_scores.append(scores)
                    all_tp.append(tp)
                    all_fp.append(fp)

            mean_ap = float(np.mean(aps)) if aps else None
            per_class[names[c]] = {"AP50": ap50, "AP": mean_ap, "num_gt": n_gt}
            ap50_list.append(ap50)
            ap_list.append(mean_ap)

        precision = recall = f1 = None
        best_conf = None
        if all_scores:
            scores = np.concatenate(all_scores)
            tp = np.concatenate(all_tp)
            fp = np.concatenate(all_fp)
            total_gt = int(self._n_gt.sum())
            best = (-1.0, None, None, None)
            for thr in np.arange(0.05, 1.0, 0.05):
                sel = scores >= thr
                if not sel.any():
                    continue
                t = float(tp[sel].sum())
                f = float(fp[sel].sum())
                p = t / max(t + f, 1e-16)
                r = t / max(total_gt, 1)
                this_f1 = 2 * p * r / max(p + r, 1e-16)
                if this_f1 > best[0]:
                    best = (this_f1, p, r, float(thr))
            f1, precision, recall, best_conf = best

        valid_ap50 = [v for v in ap50_list if v is not None]
        valid_ap = [v for v in ap_list if v is not None]

        return {
            "mAP50": float(np.mean(valid_ap50)) if valid_ap50 else None,
            "mAP50_95": float(np.mean(valid_ap)) if valid_ap else None,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "conf_at_best_f1": best_conf,
            "per_class": per_class,
            "zero_gt_classes": zero_gt,
            "num_images": int(self._img_count),
            "max_dets": int(self.max_dets),
            "iou_thresholds": [float(t) for t in self.iou_thresholds],
        }
