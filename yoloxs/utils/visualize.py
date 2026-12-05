"""画框工具（§3 utils/visualize.py）。"""

import cv2
import numpy as np

__all__ = ["get_color", "draw_bboxes"]


def _build_palette(n=100, seed=7):
    rng = np.random.default_rng(seed)
    colors = []
    for _ in range(n):
        # 亮度拉高一点，保证深色背景上也能看清
        c = rng.integers(60, 256, size=3)
        colors.append(tuple(int(v) for v in c[::-1]))  # BGR
    # 前几个固定成易辨识的原色
    fixed = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 200), (0, 255, 255)]
    for i, c in enumerate(fixed):
        colors[i] = c
    return colors


PALETTE = _build_palette()


def get_color(cls_id):
    return PALETTE[int(cls_id) % len(PALETTE)]


def draw_bboxes(img, boxes, scores=None, cls_ids=None, class_names=None, thickness=None, show_score=True):
    """在原图副本上画框，返回新图。

    Args:
        img: BGR ndarray
        boxes: (N,4) xyxy 原图尺度
        scores: (N,) 或 None
        cls_ids: (N,) 或 None
        class_names: 类别名列表；含非 ASCII 字符时只用 id（cv2.putText 不支持中文）
    """
    out = img.copy()
    if boxes is None or len(boxes) == 0:
        return out

    h, w = out.shape[:2]
    if thickness is None:
        thickness = max(1, int(round(min(h, w) / 400)))
    font_scale = max(0.4, min(h, w) / 1200.0)

    boxes = np.asarray(boxes, dtype=np.float32)
    for i in range(boxes.shape[0]):
        x1, y1, x2, y2 = boxes[i]
        cls_id = int(cls_ids[i]) if cls_ids is not None else 0
        color = get_color(cls_id)

        x1, y1 = int(max(0, x1)), int(max(0, y1))
        x2, y2 = int(min(w - 1, x2)), int(min(h - 1, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        label = ""
        if class_names is not None and 0 <= cls_id < len(class_names):
            name = str(class_names[cls_id])
            label = name if name.isascii() else str(cls_id)
        elif cls_ids is not None:
            label = str(cls_id)
        if scores is not None and show_score:
            label = f"{label} {float(scores[i]):.2f}" if label else f"{float(scores[i]):.2f}"
        if not label:
            continue

        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = y1 - 4 if y1 - th - base - 4 > 0 else y2 + th + 4
        cv2.rectangle(out, (x1, ty - th - base), (x1 + tw + 2, ty + base), color, -1)
        cv2.putText(
            out, label, (x1 + 1, ty - base // 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness
        )
    return out
