"""动态尺寸规划（开发文档 §4.6.2 / §4.6.4 / §4.6.5）。

两个入口：
- `plan_batch(aspect, rng)`：训练用。按 batch 内长宽比中位数 + 像素预算 + jitter 算 (W, H)。
- `plan_single(w0, h0)`：验证/推理用。逐图按面积预算 / max_side / upscale_limit 算 (W, H)，jitter 恒 1.0。

约定：返回值一律 `(W, H)`（宽、高），与配置 `input_size: [W, H]` 同序；
数据集内部再转成 `net_hw = (H, W)`（§4.2）。
"""

import numpy as np

__all__ = ["SizePlanner", "estimate_pad_ratio", "ASPECT_MIN", "ASPECT_MAX"]

ASPECT_MIN, ASPECT_MAX = 0.1, 10.0


class SizePlanner:
    def __init__(self, cfg):
        data = cfg.get("data", cfg)
        dyn = data.get("dynamic", {})

        self.size_mode = data.get("size_mode", "dynamic")
        self.stride = int(dyn.get("stride", 32))
        self.target_pixels = float(dyn.get("target_pixels", 409600))
        jitter = dyn.get("jitter", [0.7, 1.3])
        self.jitter = (float(jitter[0]), float(jitter[1]))
        self.min_side = int(dyn.get("min_side", 256))
        self.max_side = int(dyn.get("max_side", 1280))
        self.upscale_limit = float(dyn.get("upscale_limit", 2.0))

        in_w, in_h = data.get("input_size", [640, 640])
        self.fixed_size = (int(in_w), int(in_h))

    # ------------------------------------------------------------------ 工具
    def _align(self, v):
        """对齐到 stride 的倍数（四舍五入），并保证至少一个 stride。"""
        return max(self.stride, int(round(float(v) / self.stride)) * self.stride)

    # ------------------------------------------------------------------ 训练
    def plan_batch(self, aspect, rng=None):
        """训练用：batch 级统一尺寸。

        Args:
            aspect: batch 内长宽比中位数（w0/h0）。
            rng: numpy Generator；None 表示不抖动（jitter=1.0）。
        """
        if self.size_mode == "fixed":
            return self.fixed_size

        r = float(np.clip(aspect, ASPECT_MIN, ASPECT_MAX))
        j = 1.0 if rng is None else float(rng.uniform(*self.jitter))

        # ① W 由像素预算与长宽比定，钳到 [min_side, max_side]
        w = self._align(np.sqrt(self.target_pixels * j * r))
        w = int(np.clip(w, self.min_side, self.max_side))
        # ② H 由 W 与 r 反推（§4.6.2 设计点 ①：不在 max_side 截断时压歪长宽比）
        h = self._align(w / r)
        h = int(np.clip(h, self.min_side, self.max_side))
        return w, h

    # -------------------------------------------------------------- 验证/推理
    def plan_single(self, w0, h0):
        """逐图动态尺寸（§4.6.4）。不强行放大到 min_side，只受 max_side / upscale_limit 约束。"""
        if self.size_mode == "fixed":
            return self.fixed_size

        w0, h0 = max(1, int(w0)), max(1, int(h0))
        scale = min(
            np.sqrt(self.target_pixels / float(w0 * h0)),
            self.max_side / float(max(w0, h0)),
            self.upscale_limit,
        )
        w = min(self._align(w0 * scale), self.max_side)
        h = min(self._align(h0 * scale), self.max_side)
        # 对齐后可能略超 max_side，再向下取整到 stride 倍数
        w = max(self.stride, w - (w % self.stride))
        h = max(self.stride, h - (h % self.stride))
        return int(w), int(h)


def estimate_pad_ratio(net_hw, aspect):
    """估算 letterbox 后灰边占比（用于 `--size-plan` 预览，§9.8 的 <10% 验收线）。

    Args:
        net_hw: (H, W) 规划出的输入尺寸。
        aspect: 原图长宽比 w0/h0。
    """
    H, W = net_hw
    r = float(np.clip(aspect, ASPECT_MIN, ASPECT_MAX))
    # 等比缩放后有效区域：宽取 min(W, H*r)
    eff_w = min(W, H * r)
    eff_h = eff_w / r
    return float(1.0 - (eff_w * eff_h) / float(W * H))
