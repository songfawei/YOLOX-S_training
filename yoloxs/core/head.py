# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
# 来源：yolox/models/yolo_head.py 的 YOLOXHead
# 处理：删除 reid / l1 可选分支与 get_losses（后者移到 yoloxs/loss/），
#       forward 只接受图像输入（§4.1 / §4.3 约定）

import math

import torch
import torch.nn as nn

from .blocks import BaseConv, DWConv

__all__ = ["YOLOXHead"]


class YOLOXHead(nn.Module):
    """解耦头：每个 level 上分类/回归各走一条 3x3 卷积，再分别出 1x1 预测。

    输出通道恒为 5 + num_classes：`[tx, ty, tw, th, obj, cls...]`。
    - 训练态：返回 `(outputs, x_shifts, y_shifts, expanded_strides)`，坐标已解码到输入尺度，
      供 SimOTA 匹配与损失使用（M2）。
    - 推理态：返回 `(B, N, 5+nc)`，obj/cls 已过 sigmoid、框已解码到输入尺度。
    """

    def __init__(
        self,
        num_classes,
        width=1.0,
        strides=(8, 16, 32),
        in_channels=(256, 512, 1024),
        act="silu",
        depthwise=False,
    ):
        super().__init__()
        self.n_anchors = 1
        self.num_classes = num_classes
        self.decode_in_inference = True  # 置 False 可拿解码前的原始输出（调试/导出用）

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()

        Conv = DWConv if depthwise else BaseConv

        for i in range(len(in_channels)):
            self.stems.append(
                BaseConv(int(in_channels[i] * width), int(256 * width), ksize=1, stride=1, act=act)
            )
            self.cls_convs.append(
                nn.Sequential(
                    *[Conv(int(256 * width), int(256 * width), ksize=3, stride=1, act=act) for _ in range(2)]
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    *[Conv(int(256 * width), int(256 * width), ksize=3, stride=1, act=act) for _ in range(2)]
                )
            )
            self.cls_preds.append(
                nn.Conv2d(int(256 * width), self.n_anchors * self.num_classes, kernel_size=1, stride=1, padding=0)
            )
            self.reg_preds.append(nn.Conv2d(int(256 * width), 4, kernel_size=1, stride=1, padding=0))
            self.obj_preds.append(nn.Conv2d(int(256 * width), self.n_anchors * 1, kernel_size=1, stride=1, padding=0))

        self.strides = list(strides)
        self.grids = [torch.zeros(1)] * len(in_channels)

    def forward(self, xin):
        outputs = []
        x_shifts, y_shifts, expanded_strides = [], [], []

        for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
            zip(self.cls_convs, self.reg_convs, self.strides, xin)
        ):
            x = self.stems[k](x)

            cls_feat = cls_conv(x)
            cls_output = self.cls_preds[k](cls_feat)

            reg_feat = reg_conv(x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)

            if self.training:
                output = torch.cat([reg_output, obj_output, cls_output], 1)
                output, grid = self.get_output_and_grid(output, k, stride_this_level, xin[0].type())
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(
                    torch.full(
                        (1, grid.shape[1]),
                        stride_this_level,
                        dtype=xin[0].dtype,
                        device=xin[0].device,
                    )
                )
            else:
                # 推理态先 sigmoid，再在 decode_outputs 里解码框
                output = torch.cat([reg_output, obj_output.sigmoid(), cls_output.sigmoid()], 1)
            outputs.append(output)

        if self.training:
            return outputs, x_shifts, y_shifts, expanded_strides

        self.hw = [x.shape[-2:] for x in outputs]
        outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)
        if self.decode_in_inference:
            return self.decode_outputs(outputs, dtype=xin[0].type())
        return outputs

    def get_output_and_grid(self, output, k, stride, dtype):
        """把 `(B, 5+nc, H, W)` 展平成 `(B, H*W, 5+nc)` 并解码到输入尺度（训练态用）。"""
        grid = self.grids[k]
        batch_size = output.shape[0]
        n_ch = 5 + self.num_classes
        hsize, wsize = output.shape[-2:]

        if grid.shape[2:4] != output.shape[2:4]:
            yv, xv = torch.meshgrid(
                [torch.arange(hsize), torch.arange(wsize)], indexing="ij"
            )
            grid = torch.stack((xv, yv), 2).view(1, 1, hsize, wsize, 2).type(dtype)
            self.grids[k] = grid

        output = output.view(batch_size, self.n_anchors, n_ch, hsize, wsize)
        output = output.permute(0, 1, 3, 4, 2).reshape(batch_size, self.n_anchors * hsize * wsize, -1)
        grid = grid.view(1, -1, 2)
        output[..., :2] = (output[..., :2] + grid) * stride
        output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
        return output, grid

    def decode_outputs(self, outputs, dtype):
        """推理态：把网格偏移 + 指数宽高还原成输入尺度下的 cxcywh。"""
        grids, strides = [], []
        for (hsize, wsize), stride in zip(self.hw, self.strides):
            yv, xv = torch.meshgrid(
                [torch.arange(hsize), torch.arange(wsize)], indexing="ij"
            )
            grid = torch.stack((xv, yv), 2).view(1, -1, 2)
            grids.append(grid)
            shape = grid.shape[:2]  # (1, h*w)，保证与 grids 同形后再 pad 一维放 stride
            strides.append(torch.full((*shape, 1), stride))
        grids = torch.cat(grids, dim=1).type(dtype)
        strides = torch.cat(strides, dim=1).type(dtype)

        outputs = torch.cat(
            [
                (outputs[..., 0:2] + grids) * strides,
                torch.exp(outputs[..., 2:4]) * strides,
                outputs[..., 4:],
            ],
            dim=-1,
        )
        return outputs

    def initialize_biases(self, prior_prob):
        """分类/置信度分支 bias 初始化（官方 1e-2），否则训练初期 obj loss 会炸。"""
        for conv in self.cls_preds:
            b = conv.bias.view(self.n_anchors, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
        for conv in self.obj_preds:
            b = conv.bias.view(self.n_anchors, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
