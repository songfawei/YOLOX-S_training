"""数据增强（自写，接口与官方等价；强度由配置控制，见 §2 D5）。

训练路径：
- 有 mosaic：4 图拼到 (2H, 2W) 画布 → 随机仿射 → 统一 resize 回 (H, W)（不改变长宽比）；
- 无 mosaic：letterbox 到 (H, W) → 随机仿射；
之后统一做 HSV、翻转（字符场景默认关闭）。
"""

import cv2
import numpy as np

from ..utils.image import PAD_COLOR, letterbox

__all__ = [
    "letterbox",
    "clip_boxes",
    "filter_boxes",
    "random_affine",
    "augment_hsv",
    "random_hflip",
    "mosaic4",
    "mixup",
    "MIN_BOX_SIDE",
    "MIN_AREA_KEEP",
]


def clip_boxes(boxes, net_hw):
    """把框裁到画布内（原地），返回同一数组。"""
    if boxes is None or len(boxes) == 0:
        return boxes
    H, W = net_hw
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, W)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, H)
    return boxes


def _valid_mask(boxes, min_size=2.0):
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)
    return (boxes[:, 2] - boxes[:, 0] >= min_size) & (boxes[:, 3] - boxes[:, 1] >= min_size)


def _affine_matrix(cx, cy, angle, scale, shear_x, shear_y, tx, ty):
    a, sx, sy = np.deg2rad(angle), np.deg2rad(shear_x), np.deg2rad(shear_y)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], np.float32)
    shear = np.array([[1, np.tan(sx), 0], [np.tan(sy), 1, 0], [0, 0, 1]], np.float32)
    scale_m = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float32)
    to_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float32)
    back = np.array([[1, 0, cx + tx], [0, 1, cy + ty], [0, 0, 1]], np.float32)
    return back @ rot @ shear @ scale_m @ to_origin


def random_affine(img, boxes, labels, degrees=0.0, translate=0.0, scale=(1.0, 1.0), shear=0.0, rng=None):
    """随机仿射（旋转/平移/缩放/错切），输出尺寸不变。

    Args:
        translate: 平移比例（相对宽/高），如 0.05 表示 ±5%。
        scale: (lo, hi) 缩放区间。
    """
    h, w = img.shape[:2]
    identity = (
        float(degrees) == 0.0
        and float(shear) == 0.0
        and float(translate) == 0.0
        and tuple(scale) == (1.0, 1.0)
    )
    if identity or rng is None:
        return img, boxes, labels

    angle = float(rng.uniform(-degrees, degrees)) if degrees else 0.0
    s = float(rng.uniform(scale[0], scale[1]))
    shx = float(rng.uniform(-shear, shear)) if shear else 0.0
    shy = float(rng.uniform(-shear, shear)) if shear else 0.0
    tx = float(rng.uniform(-translate, translate)) * w
    ty = float(rng.uniform(-translate, translate)) * h

    M = _affine_matrix(w / 2.0, h / 2.0, angle, s, shx, shy, tx, ty)
    out = cv2.warpAffine(
        img, M[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=PAD_COLOR
    )

    if boxes is None or len(boxes) == 0:
        return out, boxes, labels

    n = len(boxes)
    corners = np.stack(
        [
            boxes[:, [0, 1]],
            boxes[:, [2, 1]],
            boxes[:, [2, 3]],
            boxes[:, [0, 3]],
        ],
        axis=1,
    )  # (N,4,2)
    pts = np.concatenate([corners, np.ones((n, 4, 1), np.float32)], axis=2)
    pts = pts @ M.T
    pts = pts[..., :2]

    new_boxes = np.stack(
        [pts[..., 0].min(1), pts[..., 1].min(1), pts[..., 0].max(1), pts[..., 1].max(1)], axis=1
    ).astype(np.float32)
    new_boxes = clip_boxes(new_boxes, (h, w))

    keep = _valid_mask(new_boxes)
    return out, new_boxes[keep], labels[keep]


def augment_hsv(img, hgain=0.5, sgain=0.5, vgain=0.5, rng=None):
    """HSV 抖动（官方口径：hue 走模 180，sat/val 直接乘并截断）。"""
    if rng is None:
        return img
    gains = rng.uniform(-1, 1, 3) * np.array([hgain, sgain, vgain]) + 1

    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    dtype = img.dtype
    x = np.arange(0, 256, dtype=np.float32)
    lut_hue = ((x * gains[0]) % 180).astype(dtype)
    lut_sat = np.clip(x * gains[1], 0, 255).astype(dtype)
    lut_val = np.clip(x * gains[2], 0, 255).astype(dtype)

    hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def random_hflip(img, boxes, labels, p=0.0, rng=None):
    """水平翻转（字符类必须关闭，§2 D5）。"""
    if rng is None or p <= 0 or rng.random() >= p:
        return img, boxes, labels
    w = img.shape[1]
    img = np.ascontiguousarray(img[:, ::-1])
    if boxes is not None and len(boxes):
        boxes = boxes.copy()
        x1 = boxes[:, 0].copy()
        boxes[:, 0] = w - boxes[:, 2]
        boxes[:, 2] = w - x1
    return img, boxes, labels


def _paste(canvas, img, boxes, labels, ox, oy):
    """把 img 贴到画布 (ox, oy)（可为负），返回落在画布内的框。"""
    ch, cw = canvas.shape[:2]
    h, w = img.shape[:2]

    x1, y1 = max(ox, 0), max(oy, 0)
    x2, y2 = min(ox + w, cw), min(oy + h, ch)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)

    canvas[y1:y2, x1:x2] = img[y1 - oy : y2 - oy, x1 - ox : x2 - ox]

    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)

    b = boxes.copy()
    b[:, [0, 2]] += ox
    b[:, [1, 3]] += oy
    before = b.copy()
    b = clip_boxes(b, (ch, cw))
    return filter_boxes(b, labels, before, (ch, cw))


MIN_BOX_SIDE = 8.0  # 增强后宽或高小于该值（网络输入尺度）直接丢弃
MIN_AREA_KEEP = 0.4  # 被画布/拼贴切掉后，剩余面积占原面积的比例下限


def filter_boxes(boxes, labels, before, net_hw, min_side=MIN_BOX_SIDE, min_keep=MIN_AREA_KEEP):
    """丢弃"太小"和"被裁掉大半"的框。

    Args:
        boxes: 已经 clip 到 net_hw 的框 (N,4)
        before: clip 之前的同批框 (N,4)，用来算面积保留比例
        net_hw: (H, W)

    mosaic 拼贴与随机平移会把字符切在画布边缘，若仍保留完整类名，等于给模型喂
    "半个字 = 某个字符"的错标；字符这类强结构目标宁缺毋滥。
    """
    if boxes is None or len(boxes) == 0:
        return boxes, labels

    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    keep = (w >= min_side) & (h >= min_side)

    if before is not None and len(before) == len(boxes):
        area_now = np.maximum(w, 0) * np.maximum(h, 0)
        area_before = np.maximum(before[:, 2] - before[:, 0], 1e-6) * np.maximum(before[:, 3] - before[:, 1], 1e-6)
        keep &= (area_now / area_before) >= min_keep

    if not keep.all():
        boxes = boxes[keep]
        labels = None if labels is None else labels[keep]
    return boxes, labels


def mosaic4(items, net_hw, rng, scale_range=(0.85, 1.15), jitter=0.2):
    """4 图拼贴：在 (2H, 2W) 画布上拼好后**裁中心 (H, W) 窗口**（§4.6.3）。

    为什么是裁剪而不是 resize：resize 会把 4 张图整体降采样 2 倍，mosaic 样本里的
    目标只有验证时的一半大小（实测框高 52.8px vs 102.0px）；裁剪保持目标尺度不变
    （≈letterbox 尺度），与官方 YOLOX mosaic4 的口径一致。

    每张图按"铺满所在象限"的比例缩放（`max`），再带抖动放置，因此画布基本无灰洞。

    Args:
        items: [(img, boxes, labels)] × 4，坐标为各自原图尺度。
        net_hw: 本 batch 的目标 (H, W)。
    """
    H, W = int(net_hw[0]), int(net_hw[1])
    canvas = np.full((2 * H, 2 * W, 3), PAD_COLOR, dtype=np.uint8)

    quadrants = [(0, 0), (W, 0), (0, H), (W, H)]
    out_boxes, out_labels = [], []

    for (img, boxes, labels), (qx, qy) in zip(items, quadrants):
        h, w = img.shape[:2]
        base = max(W / float(w), H / float(h))  # 铺满象限
        s = base * float(rng.uniform(*scale_range))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

        cx = qx + W / 2.0 + float(rng.uniform(-jitter, jitter)) * W
        cy = qy + H / 2.0 + float(rng.uniform(-jitter, jitter)) * H
        ox, oy = int(round(cx - nw / 2.0)), int(round(cy - nh / 2.0))

        scaled = boxes * s if boxes is not None and len(boxes) else np.zeros((0, 4), np.float32)
        b, l = _paste(canvas, resized, scaled, labels, ox, oy)
        if len(b):
            out_boxes.append(b)
            out_labels.append(l)

    if out_boxes:
        boxes = np.concatenate(out_boxes, 0).astype(np.float32)
        labels = np.concatenate(out_labels, 0).astype(np.int64)
        if len(boxes) > 120:  # 官方 max_labels 口径，避免拼贴后框爆炸
            keep = rng.choice(len(boxes), 120, replace=False)
            boxes, labels = boxes[keep], labels[keep]
    else:
        boxes, labels = np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)

    # ---- 中心裁剪：只取画布中央 (H, W)，目标尺度保持不变
    x0, y0 = W // 2, H // 2
    cropped = canvas[y0 : y0 + H, x0 : x0 + W].copy()
    if len(boxes):
        before = boxes.copy()
        boxes = before - np.array([x0, y0, x0, y0], np.float32)
        boxes = clip_boxes(boxes, (H, W))
        boxes, labels = filter_boxes(boxes, labels, before, (H, W))

    return cropped, boxes, labels


def mixup(img1, boxes1, labels1, img2, boxes2, labels2, rng, max_boxes=120):
    """Mixup：两图按 beta(32,32) 比例混合，框直接并集（简化版，默认关闭）。

    两张图尺寸不一致时（理论上同一 batch 内一致）把第二张 letterbox 到第一张的尺寸。
    """
    h, w = img1.shape[:2]

    if img2.shape[0] != h or img2.shape[1] != w:
        scaled, s, pad = letterbox(img2, (h, w))
        img2 = scaled
        if boxes2 is not None and len(boxes2):
            boxes2 = boxes2 * float(s) + np.array([pad[0], pad[1], pad[0], pad[1]], np.float32)
            boxes2 = clip_boxes(boxes2, (h, w))

    ratio = float(rng.beta(32.0, 32.0))
    img = (img1.astype(np.float32) * ratio + img2.astype(np.float32) * (1 - ratio)).astype(np.uint8)

    boxes_parts, label_parts = [], []
    for b, l in ((boxes1, labels1), (boxes2, labels2)):
        if b is not None and len(b):
            boxes_parts.append(b)
            label_parts.append(l)
    if not boxes_parts:
        return img, np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)

    boxes = np.concatenate(boxes_parts, 0).astype(np.float32)
    labels = np.concatenate(label_parts, 0).astype(np.int64)
    if len(boxes) > max_boxes:
        keep = rng.choice(len(boxes), max_boxes, replace=False)
        boxes, labels = boxes[keep], labels[keep]
    return img, boxes, labels
