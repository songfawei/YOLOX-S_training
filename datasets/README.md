# 数据集格式规范

本目录存放**由训练数据派生出来的清单与统计**，不放图片本体。

- 固定结构的数据集（如根目录 `TEST/`）：图片和标注留在原地，`<name>/` 下只有
  `train.txt` / `val.txt` / `split.json`，由 `scripts/split_dataset.py`（`train.bat` 自动调用）生成。
- `demo/` 由 `scripts/prepare_dataset.py` 从 `测试图片/` 生成（NTFS 硬链接，不占额外空间，且已加入 `.gitignore`）。

---

## 0. 固定结构（新数据统一用这个）

```
<dataset>/                   # 目录名即实验名，如 TEST
├── img/*.jpg                # 图片，文件名是唯一主键
├── label/*.xml              # 同名标注（YOLO 则 .txt）
└── classes.txt              # 一行一类，行序即类别编号（唯一类别来源）
```

`classes.txt` 示例（编号 = 行序，从 0 开始）：

```
0
1
...
9
C
S
T
```

空行与 `#` 注释会被忽略，BOM 容错。划分命令：

```bash
python scripts/split_dataset.py --dataset TEST --val-ratio 0.2    # 生成清单 + configs/TEST.yaml
python scripts/split_dataset.py --dataset TEST --strict           # 缺标直接失败
```

---

## 1. 目录结构（旧结构，仍兼容）

```
datasets/<name>/
├── images/
│   ├── train/*.jpg
│   └── val/*.jpg
├── annotations/
│   ├── train/*.xml        # VOC（与图片同名）；YOLO 格式则为同名 .txt
│   └── val/*.xml
├── train.txt              # 每行一个图片路径
├── val.txt
└── stats.json             # prepare_dataset.py 生成的统计（类别分布 / 尺寸 / 划分清单）
```

清单文件里的路径可以是**相对项目根**（推荐，跨机器可用）或绝对路径。读取时相对路径一律按项目根 `E:/yolox` 解析，与当前工作目录无关。

## 2. 标注查找规则

对清单里的每张图，按顺序找同名标注：

1. 图片同目录的 `同名.xml`（或 `.txt`）；
2. 图片在 `img/` 下时 → 同级 `label/同名.xml`（固定结构）；
3. `<dataset_root>/annotations/<split>/同名.xml`；
4. `<dataset_root>/annotations/同名.xml`。

都找不到 → 直接报错并给出期望路径（不静默跳过，避免"少训了一半数据"）。

## 3. VOC XML 格式

```xml
<annotation>
  <filename>20261104002937_222064_7_6927629000.jpg</filename>
  <size><width>1032</width><height>337</height><depth>3</depth></size>
  <object>
    <name>6</name>
    <bndbox><xmin>87</xmin><ymin>125</ymin><xmax>157</xmax><ymax>219</ymax></bndbox>
  </object>
</annotation>
```

- `<name>`：类别名，大小写敏感。
- `<size>`：必填，用于确定标注坐标系。
- `<bndbox>`：像素坐标，左上-右下。
- `<folder>` / `<path>` / `<source>` / `<pose>` / `<truncated>` / `<difficult>` **一律忽略**（`<path>` 常是导出机绝对路径，换机必失效）。
- `<object>` 为空 = 负样本（纯背景图），保留参与训练。
- 解析容错：坐标取整、`xmin>xmax` 自动交换、越界裁剪、宽或高 ≤1px 的框丢弃并计数（`check_dataset.py` 会报告丢弃数）。

## 4. YOLO txt 格式

```
cls_id cx cy w h      # 全部归一化到 0~1，cls_id 对应 class_names 下标
```

- 通过 `data.format: yolo` 切换。
- 此时 `data.class_names` **必须显式给出**（txt 里没有类名）。
- 图片尺寸从图片本身读取（不依赖标注文件）。

## 5. 组织自己的数据集

**方式 A：图 + xml 同目录（最简单）**

```bash
$PY scripts/prepare_dataset.py --src "D:/my_raw" --dst datasets/my --val-ratio 0.2
```

脚本会自动拆分到 `images/{train,val}` + `annotations/{train,val}`，并生成清单与 `stats.json`。

**方式 B：已符合本规范的目录**

把数据直接摆成第 1 节的结构（清单文件可省略；或自己写 `train.txt`/`val.txt`），然后在配置里指过去即可。

## 6. 划分规则（prepare_dataset.py）

- `val = floor(N × val_ratio)`。
- 按**文件名哈希**排序后划分：重跑结果一致，不随文件系统顺序变化。
- **类别分层**：保证每个类别在 train 至少 1 个框（长尾类只有 1 张图时该图必定留在 train）。
- `stats.json` 里记录了 train/val 的完整文件清单、各类框数、图像尺寸与框尺寸分布，便于复查。
