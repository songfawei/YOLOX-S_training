# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/models/losses.py 的 IOUloss
# 本项目未改动算法，仅补充中文注释与 __all__。

import torch
import torch.nn as nn

__all__ = ["IOUloss"]


class IOUloss(nn.Module):
    """IoU / GIoU 回归损失（官方口径：`loss = 1 - iou**2`，reduction 默认 none）。

    pred / target 均为 **cxcywh** 绝对像素坐标（网络输入尺度）。
    """

    def __init__(self, reduction="none", loss_type="iou"):
        super().__init__()
        self.reduction = reduction
        self.loss_type = loss_type

    def forward(self, pred, target):
        assert pred.shape[0] == target.shape[0]

        pred = pred.view(-1, 4)
        target = target.view(-1, 4)

        tl = torch.max(
            (pred[:, :2] - pred[:, 2:] / 2), (target[:, :2] - target[:, 2:] / 2)
        )
        br = torch.min(
            (pred[:, :2] + pred[:, 2:] / 2), (target[:, :2] + target[:, 2:] / 2)
        )

        area_p = torch.prod(pred[:, 2:], 1)
        area_g = torch.prod(target[:, 2:], 1)

        en = (tl < br).type(tl.type()).prod(dim=1)
        area_i = torch.prod(br - tl, 1) * en
        area_u = area_p + area_g - area_i
        iou = area_i / (area_u + 1e-16)

        if self.loss_type == "iou":
            loss = 1 - iou ** 2
        elif self.loss_type == "giou":
            # 最小外接矩形
            cx1 = torch.min(pred[:, 0] - pred[:, 2] / 2, target[:, 0] - target[:, 2] / 2)
            cy1 = torch.min(pred[:, 1] - pred[:, 3] / 2, target[:, 1] - target[:, 3] / 2)
            cx2 = torch.max(pred[:, 0] + pred[:, 2] / 2, target[:, 0] + target[:, 2] / 2)
            cy2 = torch.max(pred[:, 1] + pred[:, 3] / 2, target[:, 1] + target[:, 3] / 2)
            area_c = (cx2 - cx1) * (cy2 - cy1)
            loss = 1 - iou + (area_c - area_u) / (area_c + 1e-16)
        else:
            raise ValueError(f"不支持的 iou 损失类型: {self.loss_type}（只支持 iou / giou）")

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        return loss
