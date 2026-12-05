# 许可与来源声明

本项目为 Megvii YOLOX 的**核心结构移植 + 自建工程层**（开发文档 §1.5 方案 C）。

## 移植文件清单

| 本项目文件 | 上游来源 | 处理 |
|---|---|---|
| `yoloxs/core/blocks.py` | Megvii YOLOX `yolox/models/network_blocks.py` | 原样移植，仅改 import |
| `yoloxs/core/darknet.py` | `yolox/models/darknet.py` | 原样移植，仅改 import |
| `yoloxs/core/pafpn.py` | `yolox/models/yolox_pafpn.py` | 原样移植，仅改 import |
| `yoloxs/core/head.py` | `yolox/models/yolo_head.py` | 移植 `YOLOXHead`，删除 `reid` / `l1` 可选分支与 `get_losses`（后者见 `yoloxs/loss/`） |
| `yoloxs/core/yolox.py` | `yolox/models/yolox.py` | 移植 `YOLOX` 主体（`forward` 只接受图像）；`get_model` 为本项目自写 |
| `yoloxs/loss/iou_loss.py` | `yolox/models/losses.py` | 原样移植 `IOUloss`（iou / giou），补充中文注释 |
| `yoloxs/loss/simota.py` | `yolox/models/yolo_head.py`（`simota_matching`，即 classic 的 `dynamic_k_matching`） | 从 head 抽出为独立函数，不再依赖 head 实例状态 |
| `yoloxs/loss/yolox_loss.py` | `yolox/models/yolo_head.py`（`get_losses` / `get_geometry_constraint` / `get_assignments`） | 抽成独立 `YOLOXLoss.forward(pred, targets)`；删除 reid / l1 分支与 CUDA OOM 降级逻辑；训练态各 level 输出在此拼接 |
| `yoloxs/utils/boxes.py` | `yolox/utils/boxes.py` | 保留 `bboxes_iou` / 坐标变换 / `multiclass_nms` / `postprocess`；新增 numpy 版 `decode_outputs`；去掉 COCO json 相关部分 |
| `yoloxs/utils/ema.py` | `yolox/utils/ema.py` | 原样移植 `ModelEMA`（保留 decay 预热公式），去掉分布式相关部分 |

上游项目：https://github.com/Megvii-BaseDetection/YOLOX

## 许可

上游代码采用 **Apache License 2.0**。本项目中所有移植文件头部保留：

```
# Ported from Megvii YOLOX (Apache-2.0) — https://github.com/Megvii-BaseDetection/YOLOX
```

使用、分发本项目时须同时遵守 Apache-2.0 的署名与变更说明要求。

## 预训练权重

`yolox_s.pth` 下载自上游 Release `0.1.1rc0`，仅用于迁移学习；权重文件不入库（见 `.gitignore`）。

## 自写部分

`yoloxs/config.py`、`yoloxs/data/`、`yoloxs/engine/`、`yoloxs/utils/`（除 boxes/ema 为移植）`yoloxs/loss/`（结构移植、接口重写）、`scripts/` 为本项目自写，版权归本项目所有，仍按 Apache-2.0 分发。
