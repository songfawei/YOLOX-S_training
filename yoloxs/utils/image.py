"""中文路径安全的图像读写 + letterbox（开发文档 §10 风险表：`cv2.imread` 遇中文路径返回 None）。"""

from pathlib import Path

import cv2
import numpy as np

__all__ = ["imread_unicode", "imwrite_unicode", "letterbox", "restore_boxes", "PAD_COLOR"]

PAD_COLOR = (114, 114, 114)  # 与 YOLOX 官方一致


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """用 `np.fromfile + cv2.imdecode` 读图，规避 Windows 中文路径问题。

    Returns:
        BGR ndarray；读失败返回 None。
    """
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path, img, quality=95):
    """`cv2.imencode + tofile` 写图，同样规避中文路径；返回是否成功。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(str(p))
    return True


def letterbox(img, net_hw, color=PAD_COLOR):
    """等比缩放 + 居中补边到 `net_hw=(H, W)`（§4.2 契约）。

    Returns:
        (img, scale, (dw, dh))
        `scale` 为缩放比（x/y 相同，故为标量）；`dw/dh` 为**左/上**补边像素数。
        还原：`x_ori = (x_net - dw) / scale`。
    """
    h, w = img.shape[:2]
    net_h, net_w = int(net_hw[0]), int(net_hw[1])

    if (h, w) == (net_h, net_w):
        return img, 1.0, (0, 0)

    scale = min(net_h / h, net_w / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    # 极端情况下 min() 取整可能越界 1px，钳一下
    new_w = max(1, min(new_w, net_w))
    new_h = max(1, min(new_h, net_h))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw, dh = (net_w - new_w) // 2, (net_h - new_h) // 2
    out = cv2.copyMakeBorder(
        resized,
        dh,
        net_h - new_h - dh,
        dw,
        net_w - new_w - dw,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return out, float(scale), (dw, dh)


def restore_boxes(boxes, scale, pad, net_hw=None):
    """网络输入尺度 xyxy → 原图尺度（§4.2 还原公式）。boxes: (N,4) ndarray。"""
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    dw, dh = pad
    out = np.array(boxes, dtype=np.float32, copy=True)
    out[:, [0, 2]] = (out[:, [0, 2]] - dw) / max(scale, 1e-12)
    out[:, [1, 3]] = (out[:, [1, 3]] - dh) / max(scale, 1e-12)
    return out
