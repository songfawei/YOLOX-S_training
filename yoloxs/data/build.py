"""按 config 构建 Dataset / Sampler / DataLoader（§3 data/build.py）。"""

import numpy as np
from torch.utils.data import DataLoader

from .collate import collate_fn
from .dataset import build_dataset
from .sampler import AspectBatchSampler
from .sizing import SizePlanner

__all__ = ["build_datasets", "make_shapes", "make_train_loader", "make_val_loader"]


def build_datasets(cfg):
    """构建 train / val 数据集；class_names 留空时由训练集标注自动收集并回写 cfg（§5.3）。"""
    data = cfg["data"]
    seed = int(cfg.get("seed", 0))
    names = data.get("class_names") or None

    train_ds = build_dataset(data["train_ann"], names, cfg, training=True, seed=seed)
    names = train_ds.class_names
    data["class_names"] = names  # 模型 / 损失 / 报告都以这里为准

    val_ds = build_dataset(data["val_ann"], names, cfg, training=False, seed=seed)
    return train_ds, val_ds


def make_shapes(dataset):
    """与 dataset 共享的尺寸表 (N,2) int32，由 sampler 写入 (H, W)。"""
    shapes = np.zeros((len(dataset), 2), dtype=np.int32)
    dataset.batch_shapes = shapes
    return shapes


def _dataloader(dataset, sampler, num_workers):
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=int(num_workers),
        collate_fn=collate_fn,
        pin_memory=False,
        persistent_workers=False,  # Windows spawn：每 epoch 重建，避免尺寸表陈旧
    )


def make_train_loader(cfg, dataset, shapes, epoch):
    dyn = cfg["data"]
    planner = SizePlanner(cfg)
    sampler = AspectBatchSampler(
        aspects=dataset.aspects,
        sizes=dataset.sizes,
        planner=planner,
        batch_size=int(cfg["train"]["batch_size"]),
        seed=int(cfg.get("seed", 0)),
        epoch=epoch,
        sort_jitter=float(dyn.get("dynamic", {}).get("sort_jitter", 0.15)),
        mode="train",
        batch_shapes=shapes,
    )
    dataset.set_epoch(epoch)
    return _dataloader(dataset, sampler, dyn.get("num_workers", 4)), sampler


def make_val_loader(cfg, dataset, shapes):
    planner = SizePlanner(cfg)
    sampler = AspectBatchSampler(
        aspects=dataset.aspects,
        sizes=dataset.sizes,
        planner=planner,
        batch_size=1,
        seed=int(cfg.get("seed", 0)),
        epoch=0,
        sort_jitter=0.0,
        mode="val",
        batch_shapes=shapes,
    )
    dataset.set_epoch(0)
    # 验证固定 batch=1 + 逐图动态（§4.6.4），与 val.py 走完全相同的路径
    return _dataloader(dataset, sampler, min(2, int(cfg["data"].get("num_workers", 4)))), sampler
