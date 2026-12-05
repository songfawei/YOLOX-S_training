"""batch 拼装（开发文档 §4.2 collate 契约）。

输出：
    images  : FloatTensor (B,3,H,W)  —— 同 batch 内尺寸一致（D2b）
    targets : FloatTensor (M,6)      —— [batch_idx, cls, cx, cy, w, h]，网络输入尺度绝对像素
    img_metas: list[dict]            —— 每张的 ori_hw / net_hw / scale / pad，用于还原
"""

import numpy as np
import torch

__all__ = ["collate_fn"]


def collate_fn(batch):
    imgs = np.stack([b["img"] for b in batch], axis=0)  # (B,H,W,3) BGR uint8
    images = torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 3, 1, 2))).float()

    targets = []
    for i, b in enumerate(batch):
        boxes = b["boxes"]
        if boxes is None or len(boxes) == 0:
            continue
        wh = boxes[:, 2:4] - boxes[:, 0:2]
        cx = boxes[:, 0] + wh[:, 0] / 2.0
        cy = boxes[:, 1] + wh[:, 1] / 2.0
        targets.append(
            np.stack(
                [
                    np.full(len(boxes), i, dtype=np.float32),
                    b["labels"].astype(np.float32),
                    cx.astype(np.float32),
                    cy.astype(np.float32),
                    wh[:, 0].astype(np.float32),
                    wh[:, 1].astype(np.float32),
                ],
                axis=1,
            )
        )

    if targets:
        targets = torch.from_numpy(np.concatenate(targets, axis=0)).float()
    else:
        targets = torch.zeros((0, 6), dtype=torch.float32)

    img_metas = [
        {
            "image_path": b["image_path"],
            "ori_hw": tuple(int(v) for v in b["ori_hw"]),
            "net_hw": tuple(int(v) for v in b["net_hw"]),
            "scale": float(b["scale"]),
            "pad": tuple(int(v) for v in b["pad"]),
        }
        for b in batch
    ]
    return images, targets, img_metas
