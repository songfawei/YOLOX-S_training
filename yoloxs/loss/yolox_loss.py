# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/models/yolo_head.py 的 get_losses / get_geometry_constraint / get_assignments
# 独立性改造（§4.1）：抽成独立损失模块 YOLOXLoss.forward(pred, targets)，
#   模型 forward(x) 只吃图像；去掉 reid / l1 分支与 CUDA OOM 降级逻辑（本机 CPU）。

import torch
import torch.nn as nn
import torch.nn.functional as F

from .iou_loss import IOUloss
from .simota import simota_matching

__all__ = ["YOLOXLoss"]


class YOLOXLoss(nn.Module):
    """YOLOX 损失：IoU 回归 + Obj BCE + Cls BCE（与官方数值等价）。

    调用方式（§4.3）：
        criterion = YOLOXLoss(cfg)
        losses = criterion(pred, targets)   # pred 为训练态模型输出四元组

    Args:
        cfg: load_config() 返回值；给出时自动取 num_classes / strides / iou_loss。
        num_classes: 显式类别数，优先于 cfg 推导。
        targets: (M, 6) `[batch_idx, cls, cx, cy, w, h]`，网络输入尺度绝对像素（§4.2）。
    """

    def __init__(
        self,
        cfg=None,
        num_classes=None,
        strides=(8, 16, 32),
        iou_loss="iou",
        reg_weight=5.0,
        center_radius=1.5,
    ):
        super().__init__()
        if cfg is not None:
            names = (cfg.get("data") or {}).get("class_names")
            if num_classes is None:
                if not names:
                    raise ValueError("cfg['data']['class_names'] 为空，无法推导 num_classes（§5.3）")
                num_classes = len(names)
            strides = tuple((cfg.get("model") or {}).get("strides", strides))
            iou_loss = (cfg.get("train") or {}).get("iou_loss", iou_loss)
        if not num_classes:
            raise ValueError("YOLOXLoss 需要 num_classes")

        self.num_classes = int(num_classes)
        self.strides = list(strides)
        self.reg_weight = float(reg_weight)
        self.center_radius = float(center_radius)
        self.loss_type = iou_loss

        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.iou_loss = IOUloss(reduction="none", loss_type=iou_loss)

    # ------------------------------------------------------------------ 前向
    def forward(self, pred, targets):
        """pred: (outputs, x_shifts, y_shifts, expanded_strides)；targets: (M,6) 或空。"""
        outputs, x_shifts, y_shifts, expanded_strides = pred
        if isinstance(outputs, (list, tuple)):
            # 官方 get_losses 口径：各 level 按通道拼成 (B, sum(h*w), 5+nc)
            outputs = torch.cat(outputs, 1)
        device = outputs.device
        bs, n_anchors, _ = outputs.shape

        bbox_preds = outputs[:, :, :4]
        obj_preds = outputs[:, :, 4:5]
        cls_preds = outputs[:, :, 5:]

        x_shifts = torch.cat(x_shifts, 1)[0]
        y_shifts = torch.cat(y_shifts, 1)[0]
        expanded_strides = torch.cat(expanded_strides, 1)[0]

        if targets is None:
            targets = torch.zeros((0, 6), device=device)
        targets = targets.to(device=device, dtype=torch.float32).reshape(-1, 6)

        cls_targets, reg_targets, obj_targets, fg_masks = [], [], [], []
        num_fg, num_gts = 0.0, 0.0

        for b in range(bs):
            gt = targets[targets[:, 0].long() == b][:, 1:]
            num_gt = gt.shape[0]
            num_gts += num_gt

            if num_gt == 0:
                # 纯背景图（负样本）：全部 anchor 都是 obj 负样本
                cls_targets.append(outputs.new_zeros((0, self.num_classes)))
                reg_targets.append(outputs.new_zeros((0, 4)))
                obj_targets.append(outputs.new_zeros((n_anchors, 1)))
                fg_masks.append(outputs.new_zeros(n_anchors, dtype=torch.bool))
                continue

            gt_classes = gt[:, 0].long()
            gt_bboxes = gt[:, 1:5]

            (
                gt_matched_classes,
                fg_mask,
                pred_ious_this_matching,
                matched_gt_inds,
                num_fg_img,
            ) = self._assign(
                gt_bboxes,
                gt_classes,
                bbox_preds[b],
                cls_preds[b],
                obj_preds[b],
                expanded_strides,
                x_shifts,
                y_shifts,
            )
            num_fg += num_fg_img

            # 软标签：one_hot × 匹配到的 IoU
            cls_targets.append(
                F.one_hot(gt_matched_classes.to(torch.int64), self.num_classes).float()
                * pred_ious_this_matching.unsqueeze(-1)
            )
            obj_targets.append(fg_mask.unsqueeze(-1).to(outputs.dtype))
            reg_targets.append(gt_bboxes[matched_gt_inds])
            fg_masks.append(fg_mask)

        cls_targets = torch.cat(cls_targets, 0).to(outputs.dtype)
        reg_targets = torch.cat(reg_targets, 0).to(outputs.dtype)
        obj_targets = torch.cat(obj_targets, 0).to(outputs.dtype)
        fg_masks = torch.cat(fg_masks, 0)

        denom = max(num_fg, 1.0)
        loss_iou = self.iou_loss(bbox_preds.reshape(-1, 4)[fg_masks], reg_targets).sum() / denom
        loss_obj = self.bcewithlog_loss(obj_preds.reshape(-1, 1), obj_targets).sum() / denom
        loss_cls = self.bcewithlog_loss(cls_preds.reshape(-1, self.num_classes)[fg_masks], cls_targets).sum() / denom

        total = self.reg_weight * loss_iou + loss_obj + loss_cls
        return {
            "total": total,
            "iou": loss_iou.detach(),
            "obj": loss_obj.detach(),
            "cls": loss_cls.detach(),
            "l1": outputs.new_zeros(()).detach(),
            "num_fg": float(num_fg),
            "num_gt": float(num_gts),
        }

    # -------------------------------------------------------------- 标签分配
    @torch.no_grad()
    def _geometry_constraint(self, gt_bboxes, expanded_strides, x_shifts, y_shifts):
        """只保留中心点落在 GT 中心 ±1.5×stride 内的 anchor（官方 `get_geometry_constraint`）。

        Returns:
            anchor_filter: (n,) bool 候选 anchor 掩码
            geometry_relation: (num_gt, n_candidates) bool
        """
        x_centers = ((x_shifts + 0.5) * expanded_strides).unsqueeze(0)
        y_centers = ((y_shifts + 0.5) * expanded_strides).unsqueeze(0)

        center_dist = expanded_strides.unsqueeze(0) * self.center_radius
        gt_l = gt_bboxes[:, 0:1] - center_dist
        gt_r = gt_bboxes[:, 0:1] + center_dist
        gt_t = gt_bboxes[:, 1:2] - center_dist
        gt_b = gt_bboxes[:, 1:2] + center_dist

        c_l = x_centers - gt_l
        c_r = gt_r - x_centers
        c_t = y_centers - gt_t
        c_b = gt_b - y_centers
        center_deltas = torch.stack([c_l, c_t, c_r, c_b], 2)
        is_in_centers = center_deltas.min(dim=-1).values > 0.0

        anchor_filter = is_in_centers.sum(dim=0) > 0
        geometry_relation = is_in_centers[:, anchor_filter]
        return anchor_filter, geometry_relation

    @torch.no_grad()
    def _assign(
        self,
        gt_bboxes,
        gt_classes,
        bbox_preds,
        cls_preds,
        obj_preds,
        expanded_strides,
        x_shifts,
        y_shifts,
    ):
        """单图 SimOTA 分配（官方 `get_assignments`）。"""
        num_gt = gt_bboxes.shape[0]
        anchor_filter, geometry_relation = self._geometry_constraint(
            gt_bboxes, expanded_strides, x_shifts, y_shifts
        )

        fg_mask = anchor_filter.clone()
        bbox_preds = bbox_preds[anchor_filter]
        cls_preds_ = cls_preds[anchor_filter]
        obj_preds_ = obj_preds[anchor_filter]
        num_in_boxes_anchor = bbox_preds.shape[0]

        pair_wise_ious = _bboxes_iou(gt_bboxes, bbox_preds)
        gt_cls_per_image = F.one_hot(gt_classes.to(torch.int64), self.num_classes).float()
        pair_wise_ious_loss = -torch.log(pair_wise_ious + 1e-8)

        # 匹配代价用的分类项：sqrt(cls_sigmoid * obj_sigmoid) 的 BCE（官方同款）
        cls_preds_ = (cls_preds_.float().sigmoid() * obj_preds_.float().sigmoid()).sqrt()
        pair_wise_cls_loss = F.binary_cross_entropy(
            cls_preds_.unsqueeze(0).repeat(num_gt, 1, 1),
            gt_cls_per_image.unsqueeze(1).repeat(1, num_in_boxes_anchor, 1),
            reduction="none",
        ).sum(-1)

        cost = pair_wise_cls_loss + 3.0 * pair_wise_ious_loss + 1e6 * (~geometry_relation)

        num_fg, gt_matched_classes, pred_ious_this_matching, matched_gt_inds = simota_matching(
            cost, pair_wise_ious, gt_classes, num_gt, fg_mask
        )
        return gt_matched_classes, fg_mask, pred_ious_this_matching, matched_gt_inds, num_fg


def _bboxes_iou(bboxes1, bboxes2):
    """cxcywh 形式的成对 IoU，返回 (N, M)。与官方 `bboxes_iou(..., mode='iou')` 等价的纯 torch 版本。"""
    b1_x1, b1_y1 = bboxes1[:, 0:1] - bboxes1[:, 2:3] / 2, bboxes1[:, 1:2] - bboxes1[:, 3:4] / 2
    b1_x2, b1_y2 = bboxes1[:, 0:1] + bboxes1[:, 2:3] / 2, bboxes1[:, 1:2] + bboxes1[:, 3:4] / 2
    b2_x1, b2_y1 = bboxes2[:, 0:1] - bboxes2[:, 2:3] / 2, bboxes2[:, 1:2] - bboxes2[:, 3:4] / 2
    b2_x2, b2_y2 = bboxes2[:, 0:1] + bboxes2[:, 2:3] / 2, bboxes2[:, 1:2] + bboxes2[:, 3:4] / 2

    inter_x1 = torch.max(b1_x1, b2_x1.t())
    inter_y1 = torch.max(b1_y1, b2_y1.t())
    inter_x2 = torch.min(b1_x2, b2_x2.t())
    inter_y2 = torch.min(b1_y2, b2_y2.t())

    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    return inter / (area1 + area2.t() - inter + 1e-16)
