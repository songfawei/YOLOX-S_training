"""按长宽比 sortish 分桶的 BatchSampler + batch 级尺寸预算（开发文档 §4.6.3）。

关键点：**尺寸规划在 `__init__` 里一次性算完并写入 `batch_shapes`**，
而不是在 `__iter__` 里边迭代边写。原因（§4.6.3 同样结论）：Windows 上 DataLoader 用
`spawn` 起 worker，worker 拿到的是 dataset 的**副本**；若 sampler 边迭代边写尺寸，
worker 只会看到初始化时的占位 0。预先算好 → 零通信开销、同 seed 可复现。
"""

import numpy as np
from torch.utils.data import Sampler

__all__ = ["AspectBatchSampler"]


class AspectBatchSampler(Sampler):
    """训练：按长宽比排序后按 batch 切开（带抖动），每 batch 算一个 (W, H)。
    验证：batch=1 + 逐图动态（§4.6.4）。

    Args:
        aspects: (N,) 原图长宽比 w0/h0
        sizes: (N,2) 原图 (h, w)
        planner: SizePlanner
        batch_shapes: (N,2) int32 数组，与 dataset 共享引用；写入 (H, W)
        mode: "train" | "val"
    """

    def __init__(
        self,
        aspects,
        sizes,
        planner,
        batch_size=1,
        seed=0,
        epoch=0,
        sort_jitter=0.15,
        mode="train",
        batch_shapes=None,
    ):
        self.aspects = np.asarray(aspects, dtype=np.float32)
        self.sizes = np.asarray(sizes, dtype=np.int64).reshape(-1, 2)
        self.planner = planner
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.sort_jitter = float(sort_jitter)
        self.mode = mode
        self.batch_shapes = batch_shapes

        self.batches = self._plan()

    # ------------------------------------------------------------------ 规划
    def _write(self, idxs, w, h):
        if self.batch_shapes is None:
            return
        self.batch_shapes[idxs, 0] = h
        self.batch_shapes[idxs, 1] = w

    def _plan(self):
        n = len(self.aspects)

        if self.mode == "val":
            for i in range(n):
                h0, w0 = self.sizes[i]
                w, h = self.planner.plan_single(w0, h0)
                self._write([i], w, h)
            return [[i] for i in range(n)]

        rng = np.random.default_rng(self.seed + self.epoch * 1009)

        idx = rng.permutation(n)
        # 排序键叠加 ±sort_jitter 相对抖动：0 = 严格分桶（padding 最少但 loss 波动大），
        # 数值越大混桶越多（§6.2 参数表）
        key = self.aspects[idx] * (1.0 + rng.uniform(-self.sort_jitter, self.sort_jitter, n))
        order = idx[np.argsort(key, kind="stable")]

        batches = [order[i : i + self.batch_size].tolist() for i in range(0, n, self.batch_size)]

        # 每个 batch 用长宽比中位数 + 像素预算算唯一 (W, H)
        for b in batches:
            aspect = float(np.median(self.aspects[b]))
            w, h = self.planner.plan_batch(aspect, rng)
            self._write(b, w, h)

        # batch 之间再打乱，避免"先训完条带图再训正方形图"的分布漂移
        rng.shuffle(batches)
        return batches

    # ------------------------------------------------------------------ 迭代
    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
