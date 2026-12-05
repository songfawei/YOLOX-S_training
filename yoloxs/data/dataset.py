"""VOC XML / YOLO txt 数据集（开发文档 §5 数据契约）。

统一内部表示（§4.2）：
    image_path / img(BGR) / boxes(N,4 xyxy 原图尺度) / labels(N,) / ori_hw
经增强后追加 net_hw / scale / pad，boxes 变为网络输入尺度。

注意：图片定位**只用 filename + 同目录同名规则**，XML 里的 `<folder>` / `<path>` /
`<source>` 一律忽略（§5.1：现有 184 个 xml 的 `<path>` 全部指向导出机的绝对路径）。
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..utils.image import imread_unicode
from .transforms import (
    augment_hsv,
    clip_boxes,
    filter_boxes,
    letterbox,
    mixup,
    mosaic4,
    random_affine,
    random_hflip,
)

__all__ = [
    "PROJECT_ROOT",
    "BaseDataset",
    "VOCDataset",
    "YOLODataset",
    "build_dataset",
    "read_image_list",
    "parse_voc",
    "parse_yolo",
    "collect_class_names",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# --------------------------------------------------------------------- 基础
def resolve_path(p):
    """相对路径按**项目根**解析（与 cwd 无关，清单文件可跨机器复用）。"""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def read_image_list(ann_file):
    ann_file = resolve_path(ann_file)
    if not ann_file.is_file():
        raise FileNotFoundError(
            f"清单文件不存在: {ann_file}\n"
            '  先运行: python scripts/prepare_dataset.py --src "测试图片" --dst datasets/demo'
        )
    paths = []
    for line in ann_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        paths.append(resolve_path(line))
    if not paths:
        raise ValueError(f"清单文件为空: {ann_file}")
    return paths


def find_annotation(img_path, fmt="voc"):
    """同名标注查找：先同目录，再按固定结构回退（§5.2）。

    兼容三种布局：
        TEST/img/a.jpg               → TEST/label/a.xml        （固定结构：img + label + classes.txt）
        datasets/x/images/train/a.jpg → datasets/x/annotations/train/a.xml
        datasets/x/images/a.jpg      → datasets/x/annotations/a.xml
    """
    ext = ".xml" if fmt == "voc" else ".txt"
    cand = img_path.with_suffix(ext)
    if cand.is_file():
        return cand

    stem = img_path.stem + ext

    # 固定结构：<数据集>/img/*.jpg + <数据集>/label/*.xml
    if img_path.parent.name.lower() in ("img", "image", "images", "jpegimages"):
        for d in ("label", "labels"):
            c = img_path.parent.parent / d / stem
            if c.is_file():
                return c

    # 由近及远尝试可能的 dataset 根（images/train → datasets/x；images → datasets/x）
    for root in (img_path.parent.parent, img_path.parent.parent.parent):
        for split in ("train", "val", ""):
            c = root / "annotations" / split / stem if split else root / "annotations" / stem
            if c.is_file():
                return c
        c = root / "annotations" / stem
        if c.is_file():
            return c
    return None


# --------------------------------------------------------------------- 解析
def parse_voc(xml_path):
    """解析 VOC XML。

    Returns:
        (h, w, boxes(N,4) xyxy float32, names list, dropped int)

    容错（§5.1）：坐标取整、xmin>xmax 自动交换、越界裁剪、宽或高 ≤1px 丢弃（计入 dropped）。
    """
    root = ET.parse(str(xml_path)).getroot()

    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path.name}: 缺少 <size>，无法确定图像尺寸")
    w = int(float(size.findtext("width")))
    h = int(float(size.findtext("height")))

    boxes, names, dropped = [], [], 0
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None or not name:
            dropped += 1
            continue
        x1 = float(bb.findtext("xmin"))
        y1 = float(bb.findtext("ymin"))
        x2 = float(bb.findtext("xmax"))
        y2 = float(bb.findtext("ymax"))

        bx1, bx2 = min(x1, x2), max(x1, x2)
        by1, by2 = min(y1, y2), max(y1, y2)
        bx1, bx2 = max(0.0, bx1), min(float(w), bx2)
        by1, by2 = max(0.0, by1), min(float(h), by2)
        if bx2 - bx1 <= 1 or by2 - by1 <= 1:
            dropped += 1
            continue

        boxes.append([bx1, by1, bx2, by2])
        names.append(name)

    return h, w, np.asarray(boxes, dtype=np.float32).reshape(-1, 4), names, dropped


def parse_yolo(txt_path, img_path):
    """解析 YOLO txt（cls cx cy w h，归一化）→ (h, w, boxes xyxy, labels)。"""
    from PIL import Image

    with Image.open(str(img_path)) as im:
        w, h = im.size

    rows = []
    for line_no, line in enumerate(Path(txt_path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"{txt_path}:{line_no}: YOLO 标注至少需要 5 个字段，实际为 {len(parts)} 个")
        try:
            rows.append([float(v) for v in parts[:5]])
        except ValueError as e:
            raise ValueError(f"{txt_path}:{line_no}: YOLO 标注包含非数值字段") from e

    if not rows:
        return h, w, np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)

    arr = np.asarray(rows, dtype=np.float32)
    cls = arr[:, 0].astype(np.int64)
    cx, cy = arr[:, 1] * w, arr[:, 2] * h
    bw, bh = arr[:, 3] * w, arr[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1).astype(np.float32)
    boxes = clip_boxes(boxes, (h, w))
    keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
    return h, w, boxes[keep], cls[keep]


def collect_class_names(ann_file, fmt="voc"):
    """从标注里自动收集类名并排序（§5.3：`0,1,...,9,A,B,C,S,T,Z`）。"""
    if fmt != "voc":
        raise ValueError("data.format=yolo 时必须显式给出 data.class_names（txt 里只有类下标）")
    names = set()
    for p in read_image_list(ann_file):
        ann = find_annotation(p, fmt)
        if ann is None:
            continue
        _, _, _, n, _ = parse_voc(ann)
        names.update(n)
    return sorted(names)


# ------------------------------------------------------------------- Dataset
class BaseDataset(Dataset):
    """训练/验证共用的数据集：读标注 → 按 batch 尺寸做增强/letterbox → 返回统一 dict。"""

    def __init__(self, ann_file, class_names=None, cfg=None, training=False, batch_shapes=None, seed=0, epoch=0):
        data_cfg = (cfg or {}).get("data", {})

        self.ann_file = str(ann_file)
        self.fmt = data_cfg.get("format", "voc")
        self.training = training
        self.batch_shapes = batch_shapes
        self.seed = int(seed)
        self.epoch = int(epoch)

        in_w, in_h = data_cfg.get("input_size", [640, 640])
        self.default_net_hw = (int(in_h), int(in_w))

        # 增强参数（§2 D5：字符场景默认 degrees=shear=flip=0）
        self.mosaic_prob = float(data_cfg.get("mosaic_prob", 0.0)) if training else 0.0
        self.mixup_prob = float(data_cfg.get("mixup_prob", 0.0)) if training else 0.0
        self.degrees = float(data_cfg.get("degrees", 0.0))
        self.shear = float(data_cfg.get("shear", 0.0))
        self.translate = float(data_cfg.get("translate", 0.0))
        scale = data_cfg.get("scale", [1.0, 1.0])
        self.scale = (float(scale[0]), float(scale[1]))
        self.hsv_prob = float(data_cfg.get("hsv_prob", 0.0)) if training else 0.0
        self.flip_prob = float(data_cfg.get("flip_prob", 0.0)) if training else 0.0
        self.cache_images = bool(data_cfg.get("cache_images", False))

        # 训练末尾 no_aug 阶段由 trainer 关闭（官方 no_aug 策略，§4.3）
        self.enable_mosaic = True
        self.enable_mixup = True

        self.img_files = read_image_list(ann_file)
        self._cache = {}
        self.warnings = {"dropped_boxes": 0}

        self.class_names, self.annotations = self._load_annotations(class_names)
        self.sizes = np.asarray([a["hw"] for a in self.annotations], dtype=np.int64).reshape(-1, 2)  # (N,2) h,w
        self.aspects = np.asarray([w / max(1, h) for h, w in self.sizes], dtype=np.float32)  # w0/h0

    # -------------------------------------------------------------- 读取标注
    def _load_annotations(self, class_names):
        records = []
        collected = set()

        for img_path in self.img_files:
            ann_path = find_annotation(img_path, self.fmt)
            if ann_path is None:
                ext = ".xml" if self.fmt == "voc" else ".txt"
                raise FileNotFoundError(
                    f"缺少标注文件: 期望 {img_path.with_suffix(ext)}"
                    f"（或 <数据集>/label/同名文件、datasets/*/annotations/<split>/同名文件）"
                )

            if self.fmt == "voc":
                h, w, boxes, names, dropped = parse_voc(ann_path)
                self.warnings["dropped_boxes"] += dropped
                records.append(
                    {"img": img_path, "ann": ann_path, "hw": (h, w), "boxes": boxes, "names": names, "labels": None}
                )
                collected.update(names)
            else:
                h, w, boxes, labels = parse_yolo(ann_path, img_path)
                records.append(
                    {"img": img_path, "ann": ann_path, "hw": (h, w), "boxes": boxes, "names": None, "labels": labels}
                )

        if self.fmt == "voc":
            names = list(class_names) if class_names else sorted(collected)  # 0..9, A, B, C, S, T, Z
            name_to_id = {n: i for i, n in enumerate(names)}
            for rec in records:
                ids = []
                for nm in rec["names"]:
                    if nm not in name_to_id:
                        raise ValueError(
                            f"标注类名 `{nm}` 不在 data.class_names 中（文件: {rec['ann'].name}）。\n"
                            f"  当前 class_names = {names}\n"
                            f"  如需自动收集，把 data.class_names 置为 null 后重跑。"
                        )
                    ids.append(name_to_id[nm])
                rec["labels"] = np.asarray(ids, dtype=np.int64)
        else:
            if not class_names:
                raise ValueError("data.format=yolo 时必须显式给出 data.class_names")
            names = list(class_names)
            for rec in records:
                bad = rec["labels"][(rec["labels"] < 0) | (rec["labels"] >= len(names))]
                if bad.size:
                    raise ValueError(
                        f"YOLO 标注类下标越界（文件: {rec['ann'].name}）: {sorted(set(bad.tolist()))}，"
                        f"class_names 共 {len(names)} 类"
                    )

        for rec in records:
            rec["labels"] = np.asarray(rec["labels"], dtype=np.int64)
            rec["boxes"] = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
        return names, records

    def __len__(self):
        return len(self.annotations)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    # ------------------------------------------------------------------ 原图
    def _load_raw(self, index):
        img_path = self.annotations[index]["img"]
        img = self._cache.get(index)
        if img is None:
            img = imread_unicode(img_path)
            if img is None:
                raise FileNotFoundError(f"读图失败（路径或编码问题）: {img_path}")
            if self.cache_images:
                self._cache[index] = img

        rec = self.annotations[index]
        boxes = rec["boxes"].copy()
        labels = rec["labels"].copy()

        h, w = img.shape[:2]
        ann_h, ann_w = rec["hw"]
        if (h, w) != (ann_h, ann_w) and len(boxes):
            # 图片实际尺寸与标注记录不一致时按比例校正，避免框整体偏移
            boxes[:, [0, 2]] *= w / float(ann_w)
            boxes[:, [1, 3]] *= h / float(ann_h)
        return img, boxes, labels

    def _rng(self, index):
        s = (self.seed * 1_000_003 + self.epoch * 10_007 + int(index)) % (2**32 - 1)
        return np.random.default_rng(s)

    def _net_hw(self, index):
        if self.batch_shapes is not None:
            return int(self.batch_shapes[index][0]), int(self.batch_shapes[index][1])
        return self.default_net_hw

    # ---------------------------------------------------------------- 单项读取
    def __getitem__(self, index):
        rng = self._rng(index)
        net_hw = self._net_hw(index)
        img, boxes, labels = self._load_raw(index)
        ori_hw = img.shape[:2]
        gt_boxes_ori = boxes.copy()

        if self.training:
            img, boxes, labels, scale, pad = self._augment(img, boxes, labels, net_hw, rng)
        else:
            # 验证/推理：只做 letterbox，jitter 恒 1.0（§4.6.4）
            img, scale, pad = letterbox(img, net_hw)
            if len(boxes):
                boxes = boxes * float(scale) + np.array([pad[0], pad[1], pad[0], pad[1]], np.float32)
                boxes = clip_boxes(boxes, net_hw)
                keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
                boxes, labels = boxes[keep], labels[keep]

        return {
            "image_path": str(self.annotations[index]["img"]),
            "img": img,
            "boxes": np.ascontiguousarray(boxes, dtype=np.float32),
            "labels": np.ascontiguousarray(labels, dtype=np.int64),
            "ori_hw": ori_hw,
            "net_hw": net_hw,
            "scale": float(scale),
            "pad": (int(pad[0]), int(pad[1])),
            "gt_boxes_ori": gt_boxes_ori,
        }

    # ------------------------------------------------------------------ 增强
    def _augment(self, img, boxes, labels, net_hw, rng):
        H, W = net_hw
        use_mosaic = self.enable_mosaic and self.mosaic_prob > 0 and rng.random() < self.mosaic_prob

        if use_mosaic:
            items = [(img, boxes, labels)]
            for _ in range(3):
                items.append(self._load_raw(int(rng.integers(0, len(self)))))
            img, boxes, labels = mosaic4(items, net_hw, rng)

            if self.enable_mixup and self.mixup_prob > 0 and rng.random() < self.mixup_prob:
                m_img, m_boxes, m_labels = self._load_raw(int(rng.integers(0, len(self))))
                img, boxes, labels = mixup(img, boxes, labels, m_img, m_boxes, m_labels, rng)

            img, boxes, labels = random_affine(
                img, boxes, labels, self.degrees, self.translate, self.scale, self.shear, rng
            )
            # mosaic4 内部已裁中心 (H, W)，目标尺度保持不变（不再整体 resize）
            scale, pad = 1.0, (0, 0)  # 名义值：拼贴后各图缩放不同，训练不做坐标还原
        else:
            img, s, pad = letterbox(img, net_hw)
            if len(boxes):
                boxes = boxes * float(s) + np.array([pad[0], pad[1], pad[0], pad[1]], np.float32)
            img, boxes, labels = random_affine(
                img, boxes, labels, self.degrees, self.translate, self.scale, self.shear, rng
            )
            scale = float(s)

        if self.hsv_prob > 0 and rng.random() < self.hsv_prob:
            img = augment_hsv(img, rng=rng)

        if self.flip_prob > 0:
            img, boxes, labels = random_hflip(img, boxes, labels, self.flip_prob, rng)

        before = boxes.copy() if boxes is not None and len(boxes) else boxes
        boxes = clip_boxes(boxes, net_hw)
        # 丢弃太小（<8px）与在仿射/平移中被裁掉大半（面积保留 <40%）的框
        boxes, labels = filter_boxes(boxes, labels, before, net_hw)
        if labels is None:
            labels = np.zeros((0,), np.int64)

        return img, boxes.astype(np.float32), labels.astype(np.int64), scale, pad


class VOCDataset(BaseDataset):
    """VOC 实现：格式由 `cfg['data']['format']` 决定，此处仅作为语义化入口。"""


class YOLODataset(BaseDataset):
    """YOLO 实现：格式由 `cfg['data']['format']` 决定，此处仅作为语义化入口。"""


def build_dataset(ann_file, class_names, cfg, training, batch_shapes=None, seed=0, epoch=0):
    """按配置里的 `data.format` 选择 VOC / YOLO 数据集实现。"""
    fmt = (cfg.get("data") or {}).get("format", "voc")
    cls = VOCDataset if fmt == "voc" else YOLODataset
    return cls(
        ann_file,
        class_names=class_names,
        cfg=cfg,
        training=training,
        batch_shapes=batch_shapes,
        seed=seed,
        epoch=epoch,
    )
