"""核心模型层（官方移植，见开发文档 §4.1）。"""

from .blocks import BaseConv, Bottleneck, CSPLayer, DWConv, Focus, SPPBottleneck, get_activation
from .darknet import CSPDarknet, Darknet
from .head import YOLOXHead
from .pafpn import YOLOPAFPN
from .yolox import YOLOX, get_model, resolve_device

__all__ = [
    "get_activation",
    "BaseConv",
    "DWConv",
    "Bottleneck",
    "CSPLayer",
    "SPPBottleneck",
    "Focus",
    "Darknet",
    "CSPDarknet",
    "YOLOPAFPN",
    "YOLOXHead",
    "YOLOX",
    "get_model",
    "resolve_device",
]
