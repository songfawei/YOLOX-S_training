# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/utils/ema.py（ModelEMA）
# 处理：去掉分布式相关的 update_attr 简化，保留官方 decay 预热公式。

import copy
import math

import torch

__all__ = ["ModelEMA"]


class ModelEMA:
    """指数移动平均：验证/推理一律用 EMA 权重（§1.5 术语表）。

    decay 随更新次数预热：`d = decay * (1 - exp(-updates / 2000))`，
    避免训练初期 EMA 被随机初始化权重拖住。
    """

    def __init__(self, model, decay=0.9999, updates=0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = updates
        self.num_updates = 0

    def update(self, model):
        with torch.no_grad():
            d = self.decay * (1 - math.exp(-self.num_updates / 2000))
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v *= d
                    v += (1.0 - d) * msd[k].detach()
            self.num_updates += 1

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state_dict):
        self.ema.load_state_dict(state_dict)
