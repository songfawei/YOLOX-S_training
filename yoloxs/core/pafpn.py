# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/models/yolox_pafpn.py；仅改 import（§4.1）

import torch
from torch import nn

from .blocks import BaseConv, CSPLayer, DWConv
from .darknet import CSPDarknet

__all__ = ["YOLOPAFPN"]


class YOLOPAFPN(nn.Module):
    """YOLOX 的颈部：自顶向下 FPN + 自底向上 PAN，输出 stride 8/16/32 三层。

    in_channels 是 width=1.0 时的通道数，内部按 width 缩放（§4.1 原样移植）。
    """

    def __init__(
        self,
        depth=1.0,
        width=1.0,
        in_features=("dark3", "dark4", "dark5"),
        in_channels=(256, 512, 1024),
        depthwise=False,
        act="silu",
    ):
        super().__init__()
        self.backbone = CSPDarknet(depth, width, depthwise=depthwise, act=act)
        self.in_features = in_features
        Conv = DWConv if depthwise else BaseConv

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(
            int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act
        )
        self.C3_p4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[1] * width),
            round(depth * 3),
            shortcut=False,
            depthwise=depthwise,
            act=act,
        )

        self.reduce_conv1 = BaseConv(
            int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act
        )
        self.C3_p3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[0] * width),
            round(depth * 3),
            shortcut=False,
            depthwise=depthwise,
            act=act,
        )

        # bottom-up conv
        self.bu_conv2 = Conv(int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act)
        self.C3_n3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[1] * width),
            round(depth * 3),
            shortcut=False,
            depthwise=depthwise,
            act=act,
        )

        self.bu_conv1 = Conv(int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act)
        self.C3_n4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[2] * width),
            round(depth * 3),
            shortcut=False,
            depthwise=depthwise,
            act=act,
        )

    def forward(self, input):
        """返回 (p3, p4, p5)，通道分别为 256/512/1024 × width。"""
        x = self.backbone(input)
        (c3, c4, c5) = [x[f] for f in self.in_features]

        # 自顶向下：p5 → p4 → p3
        f_out0 = self.lateral_conv0(c5)
        f_out = torch.cat([self.upsample(f_out0), c4], 1)
        f_out = self.C3_p4(f_out)
        fpn_out0 = self.reduce_conv1(f_out)

        f_out = torch.cat([self.upsample(fpn_out0), c3], 1)
        f_out = self.C3_p3(f_out)
        fpn_out1 = f_out

        # 自底向上：p3 → p4 → p5
        f_out = torch.cat([self.bu_conv2(fpn_out1), fpn_out0], 1)
        f_out = self.C3_n3(f_out)
        fpn_out2 = f_out

        f_out = torch.cat([self.bu_conv1(fpn_out2), f_out0], 1)
        f_out = self.C3_n4(f_out)

        return fpn_out1, fpn_out2, f_out

    def initialize_weights(self):
        self.backbone.initialize_weights()
