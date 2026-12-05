# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/models/yolox.py（YOLOX 主体）
# 本项目自写：get_model(cfg) / resolve_device（按开发文档 §4.1 表格口径）

import torch
from torch import nn

from .head import YOLOXHead
from .pafpn import YOLOPAFPN

__all__ = ["YOLOX", "get_model", "resolve_device"]


class YOLOX(nn.Module):
    """完整检测器：backbone（YOLOPAFPN，内含 CSPDarknet）+ 解耦头。"""

    def __init__(self, backbone=None, head=None):
        super().__init__()
        if backbone is None:
            backbone = YOLOPAFPN()
        if head is None:
            head = YOLOXHead(80)
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        """只接受图像张量（§4.3 约定）；损失一律由 `YOLOXLoss` 计算，不塞进 detections 头。"""
        return self.head(self.backbone(x))

    def initialize(self):
        if self.backbone is not None:
            self.backbone.initialize_weights()
        if self.head is not None:
            self.head.initialize_biases(1e-2)


def resolve_device(name="auto"):
    """把 `auto | cpu | cuda | cuda:0` 解析成 torch.device，配置与硬件不符时尽早报错。"""
    name = str(name or "auto")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"配置 device={name}，但当前 torch 不可用 CUDA（{torch.__version__}，"
            f"cuda_available={torch.cuda.is_available()}）；请改为 device: cpu"
        )
    return torch.device(name)


def get_model(cfg: dict, num_classes: int | None = None, device: str | None = None) -> YOLOX:
    """按配置构建模型（§4.6 与 D6 之外的部分：只负责结构，不加载权重）。

    Args:
        cfg: load_config() 的返回值。
        num_classes: 显式类别数；None 时由 `cfg["data"]["class_names"]` 推导（§5.3）。
        device: 覆盖 `cfg["device"]`。
    """
    mcfg = cfg.get("model", {})
    depth = float(mcfg.get("depth", 0.33))
    width = float(mcfg.get("width", 0.5))
    strides = tuple(mcfg.get("strides", (8, 16, 32)))
    act = mcfg.get("act", "silu")
    depthwise = bool(mcfg.get("depthwise", False))

    if num_classes is None:
        names = (cfg.get("data") or {}).get("class_names")
        if not names:
            raise ValueError("cfg['data']['class_names'] 为空，无法推导 num_classes（§5.3）")
        num_classes = len(names)

    backbone = YOLOPAFPN(depth=depth, width=width, depthwise=depthwise, act=act)
    head = YOLOXHead(
        num_classes=num_classes,
        width=width,
        strides=strides,
        in_channels=(256, 512, 1024),
        act=act,
        depthwise=depthwise,
    )
    model = YOLOX(backbone, head)
    model.initialize()

    model.to(resolve_device(device if device is not None else cfg.get("device", "auto")))
    return model
