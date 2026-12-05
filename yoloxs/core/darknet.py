# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/models/darknet.py；仅改 import（§4.1）

from torch import nn

from .blocks import BaseConv, CSPLayer, DWConv, Focus, SPPBottleneck

__all__ = ["Darknet", "CSPDarknet"]


class Darknet(nn.Module):
    """按 out_features 收集主干各 stage 的输出。"""

    def __init__(self, depth=1.0, width=1.0, in_channels=3, act="silu", depthwise=False):
        super().__init__()
        self.depth = depth
        self.width = width
        self.in_channels = in_channels
        self.act = act
        self.depthwise = depthwise

    def forward(self, x):
        outputs = {}
        x = self.stem(x)
        outputs["stem"] = x
        x = self.dark2(x)
        outputs["dark2"] = x
        x = self.dark3(x)
        outputs["dark3"] = x
        x = self.dark4(x)
        outputs["dark4"] = x
        x = self.dark5(x)
        outputs["dark5"] = x
        return {k: v for k, v in outputs.items() if k in self.out_features}


class CSPDarknet(Darknet):
    """YOLOX-s/m/l/x 共用的 CSP 主干。

    Args:
        dep_mul: depth 缩放系数（yolox_s = 0.33）
        wid_mul: width 缩放系数（yolox_s = 0.50）
    """

    def __init__(
        self,
        dep_mul,
        wid_mul,
        out_features=("dark3", "dark4", "dark5"),
        depthwise=False,
        act="silu",
    ):
        super().__init__(depth=dep_mul, width=wid_mul, depthwise=depthwise, act=act)
        assert out_features, "please provide output features of Darknet"
        self.out_features = out_features
        Conv = DWConv if depthwise else BaseConv

        base_channels = int(wid_mul * 64)  # yolox_s: 32
        base_depth = max(round(dep_mul * 3), 1)  # yolox_s: 1

        self.stem = Focus(3, base_channels, ksize=3, act=act)

        self.dark2 = nn.Sequential(
            Conv(base_channels, base_channels * 2, 3, 2, act=act),
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth, depthwise=depthwise, act=act),
        )
        self.dark3 = nn.Sequential(
            Conv(base_channels * 2, base_channels * 4, 3, 2, act=act),
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3, depthwise=depthwise, act=act),
        )
        self.dark4 = nn.Sequential(
            Conv(base_channels * 4, base_channels * 8, 3, 2, act=act),
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3, depthwise=depthwise, act=act),
        )
        self.dark5 = nn.Sequential(
            Conv(base_channels * 8, base_channels * 16, 3, 2, act=act),
            SPPBottleneck(base_channels * 16, base_channels * 16, activation=act),
            CSPLayer(
                base_channels * 16,
                base_channels * 16,
                n=base_depth,
                shortcut=False,
                depthwise=depthwise,
                act=act,
            ),
        )

    def initialize_weights(self):
        """与官方一致：BN 用 eps=1e-3 / momentum=0.03，保证与预训练权重数值口径一致。"""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-3
                m.momentum = 0.03
