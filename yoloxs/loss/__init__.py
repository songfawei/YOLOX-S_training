"""损失与标签分配（官方移植 + 独立化，见开发文档 §4.1）。"""

from .iou_loss import IOUloss
from .simota import simota_matching
from .yolox_loss import YOLOXLoss

__all__ = ["IOUloss", "simota_matching", "YOLOXLoss"]
