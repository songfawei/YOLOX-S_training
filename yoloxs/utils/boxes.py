# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/utils/boxes.py
# 处理：保留 bboxes_iou / 坐标变换 / multiclass_nms / postprocess；
#      新增 numpy 版 decode_outputs（供 ONNX 推理与导出校验用），去掉 COCO json 相关部分。

import numpy as np
import torch
import torchvision

__all__ = [
    "xyxy2cxcywh",
    "cxcywh2xyxy",
    "xywh2xyxy",
    "xyxy2xywh",
    "bboxes_iou",
    "decode_outputs",
    "multiclass_nms",
    "postprocess",
]


# ----------------------------------------------------------------- 坐标变换
def xyxy2cxcywh(boxes):
    """(N,4) xyxy → cxcywh（保持输入类型：torch / numpy）。"""
    if isinstance(boxes, torch.Tensor):
        out = boxes.clone()
    else:
        out = np.array(boxes, copy=True)
    out[..., 0] = (boxes[..., 0] + boxes[..., 2]) / 2
    out[..., 1] = (boxes[..., 1] + boxes[..., 3]) / 2
    out[..., 2] = boxes[..., 2] - boxes[..., 0]
    out[..., 3] = boxes[..., 3] - boxes[..., 1]
    return out


def cxcywh2xyxy(boxes):
    if isinstance(boxes, torch.Tensor):
        out = boxes.clone()
    else:
        out = np.array(boxes, copy=True)
    out[..., 0] = boxes[..., 0] - boxes[..., 2] / 2
    out[..., 1] = boxes[..., 1] - boxes[..., 3] / 2
    out[..., 2] = boxes[..., 0] + boxes[..., 2] / 2
    out[..., 3] = boxes[..., 1] + boxes[..., 3] / 2
    return out


def xywh2xyxy(boxes):
    if isinstance(boxes, torch.Tensor):
        out = boxes.clone()
    else:
        out = np.array(boxes, copy=True)
    out[..., 0] = boxes[..., 0] - boxes[..., 2] / 2
    out[..., 1] = boxes[..., 1] - boxes[..., 3] / 2
    out[..., 2] = boxes[..., 0] + boxes[..., 2] / 2
    out[..., 3] = boxes[..., 1] + boxes[..., 3] / 2
    return out


def xyxy2xywh(boxes):
    if isinstance(boxes, torch.Tensor):
        out = boxes.clone()
    else:
        out = np.array(boxes, copy=True)
    out[..., 2] = boxes[..., 2] - boxes[..., 0]
    out[..., 3] = boxes[..., 3] - boxes[..., 1]
    return out


# --------------------------------------------------------------------- IoU
def bboxes_iou(bboxes_a, bboxes_b, xyxy=True, mode="iou"):
    """成对 IoU / GIoU，返回 (N, M)。

    Args:
        bboxes_a: (N,4)；bboxes_b: (M,4)
        xyxy: True 表示 xyxy 口径，False 表示 cxcywh 口径。
    """
    if bboxes_a.shape[1] != 4 or bboxes_b.shape[1] != 4:
        raise IndexError("bboxes 必须是 (N,4)")

    if xyxy:
        tl = torch.max(bboxes_a[:, None, :2], bboxes_b[:, :2])
        br = torch.min(bboxes_a[:, None, 2:], bboxes_b[:, 2:])
        area_a = torch.prod(bboxes_a[:, 2:] - bboxes_a[:, :2], 1)
        area_b = torch.prod(bboxes_b[:, 2:] - bboxes_b[:, :2], 1)
    else:
        tl = torch.max(
            (bboxes_a[:, None, :2] - bboxes_a[:, None, 2:] / 2),
            (bboxes_b[:, :2] - bboxes_b[:, 2:] / 2),
        )
        br = torch.min(
            (bboxes_a[:, None, :2] + bboxes_a[:, None, 2:] / 2),
            (bboxes_b[:, :2] + bboxes_b[:, 2:] / 2),
        )
        area_a = torch.prod(bboxes_a[:, 2:], 1)
        area_b = torch.prod(bboxes_b[:, 2:], 1)

    en = (tl < br).type(tl.type()).prod(dim=2)
    area_i = torch.prod(br - tl, 2) * en
    area_u = area_a[:, None] + area_b - area_i
    iou = area_i / (area_u + 1e-16)

    if mode == "iou":
        return iou
    if mode == "giou":
        if xyxy:
            cx1 = torch.min(bboxes_a[:, None, 0], bboxes_b[:, 0])
            cy1 = torch.min(bboxes_a[:, None, 1], bboxes_b[:, 1])
            cx2 = torch.max(bboxes_a[:, None, 2], bboxes_b[:, 2])
            cy2 = torch.max(bboxes_a[:, None, 3], bboxes_b[:, 3])
        else:
            cx1 = torch.min(
                bboxes_a[:, None, 0] - bboxes_a[:, None, 2] / 2,
                bboxes_b[:, 0] - bboxes_b[:, 2] / 2,
            )
            cy1 = torch.min(
                bboxes_a[:, None, 1] - bboxes_a[:, None, 3] / 2,
                bboxes_b[:, 1] - bboxes_b[:, 3] / 2,
            )
            cx2 = torch.max(
                bboxes_a[:, None, 0] + bboxes_a[:, None, 2] / 2,
                bboxes_b[:, 0] + bboxes_b[:, 2] / 2,
            )
            cy2 = torch.max(
                bboxes_a[:, None, 1] + bboxes_a[:, None, 3] / 2,
                bboxes_b[:, 1] + bboxes_b[:, 3] / 2,
            )
        area_c = torch.prod(torch.stack([cx2 - cx1, cy2 - cy1], dim=-1), 2)
        return iou - (area_c - area_u) / (area_c + 1e-16)

    raise ValueError(f"不支持的模式: {mode}")


# ------------------------------------------------------- 输出解码（numpy）
def decode_outputs(outputs, net_hw, strides=(8, 16, 32)):
    """把网络输出 `(B, N, 5+nc)` 解码到输入尺度（cxcywh）。

    与 `YOLOXHead.decode_outputs` 数值等价，只是 numpy 实现，用于 ONNX 后处理/校验。
    注意：头部 forward 已经对 obj/cls 做过 sigmoid（与官方一致），故本函数**不再 sigmoid**，
    只负责网格偏移与 `exp(wh)*stride`。

    Args:
        outputs: (B, N, 5+nc)；reg 为 log 空间，obj/cls 为已 sigmoid 的概率。
        net_hw: (H, W) 本次前向的输入尺寸，用来还原网格大小。
        strides: 模型 stride 列表，顺序须与输出拼接顺序一致。
    """
    H, W = int(net_hw[0]), int(net_hw[1])
    grids, strides_arr = [], []
    for s in strides:
        h, w = H // s, W // s
        yv, xv = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2).astype(np.float32)
        grids.append(grid)
        strides_arr.append(np.full((1, h * w, 1), s, dtype=np.float32))
    grid = np.concatenate(grids, 1)
    stride = np.concatenate(strides_arr, 1)

    if outputs.shape[1] != grid.shape[1]:
        raise ValueError(
            f"输出 anchor 数 {outputs.shape[1]} 与 net_hw={net_hw} 推算的 {grid.shape[1]} 不一致；"
            f"检查输入尺寸是否为 32 的倍数"
        )

    xy = (outputs[..., 0:2] + grid) * stride
    wh = np.exp(outputs[..., 2:4]) * stride
    return np.concatenate([xy, wh, outputs[..., 4:]], -1).astype(np.float32)


# --------------------------------------------------------------------- NMS
def multiclass_nms(boxes, scores, nms_thr, score_thr, class_agnostic=False):
    """按类 NMS。boxes (N,4) xyxy / scores (N,nc) / 返回 (M,6) [x1,y1,x2,y2,score,cls]。"""
    num_classes = scores.shape[1]

    if class_agnostic:
        keep = torchvision.ops.nms(boxes, scores.max(1).values, nms_thr)
        return torch.cat(
            [boxes[keep], scores[keep].max(1).values[:, None], scores[keep].argmax(1)[:, None].float()], 1
        )

    cls_boxes = []
    for j in range(num_classes):
        inds = scores[:, j] > score_thr
        if inds.sum() == 0:
            continue
        b = boxes[inds]
        s = scores[inds, j]
        keep = torchvision.ops.nms(b, s, nms_thr)
        cls_boxes.append(
            torch.cat([b[keep], s[keep][:, None], torch.full((keep.numel(), 1), float(j), device=b.device)], 1)
        )
    if not cls_boxes:
        return boxes.new_zeros((0, 6))
    return torch.cat(cls_boxes, 0)


def postprocess(prediction, num_classes, conf_thre=0.7, nms_thre=0.45, class_agnostic=False):
    """(B, N, 5+nc) 解码结果 → 每图 `(M,7)`：x1,y1,x2,y2,obj_conf*cls_conf,cls。"""
    box_corner = prediction.new(prediction.shape)
    box_corner[:, :, 0] = prediction[:, :, 0] - prediction[:, :, 2] / 2
    box_corner[:, :, 1] = prediction[:, :, 1] - prediction[:, :, 3] / 2
    box_corner[:, :, 2] = prediction[:, :, 0] + prediction[:, :, 2] / 2
    box_corner[:, :, 3] = prediction[:, :, 1] + prediction[:, :, 3] / 2
    prediction = prediction.clone()
    prediction[:, :, :4] = box_corner[:, :, :4]

    output = [None] * len(prediction)
    for i, image_pred in enumerate(prediction):
        cls_conf, cls_pred = torch.max(image_pred[:, 5 : 5 + num_classes], 1, keepdim=True)

        conf_mask = (image_pred[:, 4] * cls_conf[:, 0] >= conf_thre).squeeze()
        detections = torch.cat(
            (image_pred[:, :5], cls_conf, cls_pred.float()), 1
        )[conf_mask]

        if not detections.size(0):
            output[i] = detections.new_zeros((0, 7))
            continue

        if class_agnostic:
            keep = torchvision.ops.nms(detections[:, :4], detections[:, 4] * detections[:, 5], nms_thre)
        else:
            keep = torchvision.ops.batched_nms(
                detections[:, :4], detections[:, 4] * detections[:, 5], detections[:, 6].long(), nms_thre
            )
        detections = detections[keep]
        # 按分数降序，语义与官方一致（官方默认不排，这里排一下便于下游取 top-k）
        detections = detections[detections[:, 4].argsort(descending=True)]
        detections[:, 4] = detections[:, 4] * detections[:, 5]
        output[i] = detections

    return output
