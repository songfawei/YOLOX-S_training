# YOLOX-s 通用目标检测训练工程

> 拿到即可跑：一条命令训练、一条命令验证、一条命令推理；换数据集只改配置里的 3 处，不碰 `.py`。
> 模型与损失与 Megvii YOLOX 官方实现**除分类头外逐行等价**（仅改 import、裁剪 reid/l1 分支），可加载 `yolox_s.pth` COCO 预训练权重做迁移学习。
> 核心特色：**异构尺寸自适应**——同一份数据里混有条带图（3.4:1）、正方形、1920×1080 时，按"像素预算 + 每 batch 长宽比"动态决定输入尺寸，而不是固定一档硬压。

详细设计见 [`docs/开发文档.md`](docs/开发文档.md)（v1.3）。

---

## 1. 环境准备

### 1.1 实测环境

| 项 | 实测值 |
|---|---|
| OS | Windows 11（Git Bash 执行命令） |
| Python | 3.10.6（`C:/Users/SSFF/AppData/Local/Programs/Python/Python310/python.exe`） |
| torch | 2.14.0+cpu / torchvision 0.29.0+cpu |
| GPU | 无（CPU 训练，`batch=4`、`workers=4`） |
| 数据 | 184 图 / 184 XML / 1812 框 / 16 类 |

> 有 GPU 时只改配置一行：`device: cuda:0`。

### 1.2 安装

```bash
PY="C:/Users/SSFF/AppData/Local/Programs/Python/Python310/python.exe"
cd /e/yolox
$PY -m pip install -r requirements.txt
```

本机几乎已满足（cv2 / numpy / pyyaml / tqdm / tensorboard / onnx / onnxruntime / Pillow 均已安装），pip 只会补缺失项。

> `pycocotools` **不在** `requirements.txt` 里：它只用于开发期 mAP 交叉校验（本项目已用它验过，Δ=0.00000），运行不依赖。

### 1.3 PowerShell / cmd 差异

Git Bash 的写法换成其他 shell 需改三处：`PY="..."` → `$env:PY="..."`（PS）/ `set PY=...`（cmd）；`cd /e/yolox` → `cd E:\yolox`；`cp` → `copy`。

---

## 2. 快速开始（复制即可）

日常只需要一条命令（Windows：双击 `train.bat` 或在 cmd 里跑）：

```bat
train.bat                        :: 读 TEST\{img,label,classes.txt} → 8:2 划分 → 生成 configs/TEST.yaml → 训练
train.bat D:\data\TEST           :: 换数据集（目录名即实验名，配置生成到 configs\TEST.yaml）
train.bat TEST --max-iters 20    :: 额外参数原样传给 scripts\train.py（冒烟用）
```

`train.bat` 会先定位装有 torch 的 Python（`.venv` → `py -3.10` → `python`），
再依次跑「划分 + 生成配置」与训练，任一步失败立即中止。
训练启动后会自动拉起实时看板，并在控制台打印 `http://127.0.0.1:8080/?exp=<数据集名>`
（端口被占自动顺延；加 `--no-dashboard` 可关闭，详见 §11）。
生成的 `configs/<数据集名>.yaml` **训练与测试共用**：`val.py` / `infer.py` 直接 `-f` 同一个文件即可，
类别与编号始终来自该数据集的 `classes.txt`。

下面是把步骤拆开的等价写法（Git Bash / 排错用）：

```bash
PY="C:/Users/SSFF/AppData/Local/Programs/Python/Python310/python.exe"
cd /e/yolox

# 0) 模型自检（几秒）：前向 shape + 参数量，改过 yoloxs/core 后先跑这个
$PY scripts/check_model.py -f configs/yolox_s_demo.yaml

# 1) 从原始目录生成规范数据集（硬链接 + 8:2 分层划分 + stats.json）
$PY scripts/prepare_dataset.py --src "测试图片" --dst datasets/demo --val-ratio 0.2 --seed 0

# 2) 数据体检（类别分布 / 越界框 / 缺标 / 读图 / 抽查可视化）
$PY scripts/check_dataset.py -f configs/yolox_s_demo.yaml --vis 8

# 2b) 尺寸规划预览（打印每档与每 batch 的 (W,H) 与灰边占比）
$PY scripts/check_dataset.py -f configs/yolox_s_demo.yaml --size-plan

# 3) 冒烟训练（20 iter，CPU 约 1–2 分钟，验证链路通不通）
$PY scripts/train.py -f configs/yolox_s_demo.yaml --max-iters 20 --exp-name smoke

# 4) 正式训练（CPU 约 3–6 小时；GPU 约 20 分钟）
$PY scripts/train.py -f configs/yolox_s_demo.yaml

# 5) 断点续训
$PY scripts/train.py -f configs/yolox_s_demo.yaml --resume workdirs/yolox_s_demo/last_ckpt.pth

# 6) 验证（用 best 权重出 mAP）
$PY scripts/val.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth

# 6b) 串级评估（字符/串号类必看：整串正确率 + CER，比 mAP 更接近业务）
$PY scripts/eval_sequence.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth

# 7) 单图推理（出框图 + 控制台检测列表）
$PY scripts/infer.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth \
    --source "测试图片/20261104002937_222064_7_6927629000.jpg"

# 8) 批量目录推理（vis/*.jpg + detections.csv）
$PY scripts/infer_dir.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth \
    --source datasets/demo/images/val --out workdirs/yolox_s_demo/pred_val

# 9) 导出 ONNX（opset12 + 动态 H/W，自动用三档尺寸校验数值一致性）
$PY scripts/export_onnx.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth
```

---

## 3. 数据准备

### 3.1 支持的标注格式

**VOC XML（默认）**

```xml
<annotation>
  <filename>xxx.jpg</filename>
  <size><width>1032</width><height>337</height><depth>3</depth></size>
  <object>
    <name>6</name>
    <bndbox><xmin>87</xmin><ymin>125</ymin><xmax>157</xmax><ymax>219</ymax></bndbox>
  </object>
</annotation>
```

- `<name>` 即类别名，大小写敏感，须与 `class_names` 严格匹配。
- **图片定位只用 `filename` + 同目录同名规则**；`<folder>` / `<path>` / `<source>` 一律忽略（现有 xml 的 `<path>` 指向导出机的绝对路径，用了必然找不到图）。
- `<object>` 为空 = 负样本（纯背景），保留参与训练。
- 容错：坐标取整、`xmin>xmax` 自动交换、越界裁剪、宽或高 ≤1px 丢弃并计数告警。

**YOLO txt（可选）**

```
cls_id cx cy w h     # 归一化 0~1
```

用 `data.format: yolo` 切换；此时 `class_names` **必须显式给出**（txt 里只有类下标）。

### 3.2 目录规范

**固定结构（`train.bat` / `split_dataset.py` 使用，新数据统一这样放）**

```
<dataset>/                    # 目录名即实验名，如 TEST
├── img/*.jpg                 # 图片，文件名是唯一主键
├── label/*.xml               # 同名标注（YOLO 则 .txt），与 img 一一对应
└── classes.txt               # 一行一类，行序即类别编号
```

- `classes.txt` 是**唯一的类别来源**：`data.class_names: auto` 读它，`num_classes` 由行数推导。
  空行与 `#` 注释忽略、BOM 容错；重复类名直接报错（编号不能有歧义）。
- 划分与配置由 `scripts/split_dataset.py` 生成（`train.bat` 自动调用），产物：
  `datasets/<name>/train.txt`、`val.txt`、`split.json`（含类别分布与一一对应检查结果）、`configs/<name>.yaml`。
- 图片与标注**一一对应**：缺同名标注的图会被剔除并告警（`--strict` 直接失败）；
  有标无图、同名不同扩展名（`a.jpg` + `a.png`）、标注里出现 `classes.txt` 之外的类名都会明确报错。
- 标注查找顺序：图片同目录 → `<dataset>/label/` → `annotations/<split>/` → `annotations/`。

**旧结构（仍兼容，`datasets/demo` 用这套）**

```
datasets/<name>/
├── images/train/*.jpg
├── images/val/*.jpg
├── annotations/train/*.xml     # 与图片同名（yolo 格式则为 .txt）
├── annotations/val/*.xml
├── train.txt                   # 每行一个图片路径（相对项目根或绝对路径）
├── val.txt
└── stats.json                  # prepare_dataset.py 生成
```

`prepare_dataset.py` 支持两种输入：①图与 xml 同目录（当前 `测试图片/`）→ 自动拆分；②已符合规范 → 只生成 `train.txt/val.txt`。文件搬运用 **NTFS 硬链接**（零额外空间），失败自动回退复制。

### 3.3 划分规则

- `val = floor(N × val_ratio)`，184 张 → **148 训 / 36 验**（默认不留 test；加 `--test-ratio 0.15` 再从 train 切出独立测试集）。
- 按**文件名哈希**排序后划分：重跑结果完全一致，不随文件系统顺序漂移。
- **分层 + 双向约束**：先按"全库图片数"从稀有类开始，保证每类在 val 至少 `--min-val-per-class`（默认 2）张；
  任何一张图进 val/test 后，train 里该类的图数必须仍 ≥1（避免把类训丢）。
- **手改的超参不会被重新划分冲掉**：`split_dataset.py` 只覆盖 `data` 里的数据来源键
  （`format/dataset_dir/classes_file/train_ann/val_ann/test_ann`），`train`/`model`/`test` 整段与
  `data` 的增强参数保留原值 —— 之前"每次 train.bat 都把 clip_grad 改回 0.1"的坑已修。

样本极少的类可能仍然进不了 val（如 `A` 全库只有 1 张图，留给 train 才不至于训丢），
此时该类 AP 记 `null`、不计入 mAP 分母（`check_dataset.py` / `val.py` 都会明确提示），
`split.json` 与划分日志里也会标出"val 覆盖偏少"的类。

实测计数（与开发文档 §9.2 完全一致，合计 1812）：

| 类 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | A | B | C | S | T | Z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 框数 | 582 | 68 | 202 | 72 | 47 | 43 | 325 | 112 | 49 | 47 | 1 | 124 | 58 | 11 | 59 | 12 |

---

## 4. 动态尺寸（核心机制）

### 4.1 为什么不能写死一档

| 场景 | 固定 640×640 | 固定 960×320 |
|---|---|---|
| 条带图 3.4:1（本数据集主体） | 有效高度只剩 186–209px，上下 67%–77% 是灰边 | 合适 |
| 正方形 1:1 | 可占满，但为此选 640×640 会让条带图损失约 2/3 有效高度 | 有效宽度只剩 320px |
| 1920×1080 | 缩到 640×360，上下各 140px 灰边 | 宽被压到 960，小字符直接糊掉 |

结论：**输入尺寸必须由数据本身的长宽比决定**。

### 4.2 训练：长宽比分桶 + batch 级统一尺寸

```
每个 epoch：indices 打乱 → 按长宽比排序（叠加 ±15% 抖动）→ 每 batch_size 个切一刀
每个 batch：W = clamp(round(sqrt(P*jitter*r)/32)*32, min_side, max_side)
            H = clamp(round(W/r/32)*32,            min_side, max_side)
            r = 该 batch 长宽比中位数，jitter ~ U(0.7, 1.3)
batch 顺序再打乱（避免"先训完条带图再训正方形图"的分布漂移）
```

- **同 batch 内所有图 letterbox 到同一 (W,H)**：各自保留比例，只是 padding 量不同，不会变形。
- 尺寸表 `batch_shapes` 在 sampler 初始化时**一次性算完**再交给 DataLoader：Windows 用 `spawn` 起 worker，worker 拿到的是 dataset 副本，若边迭代边写尺寸，worker 只会看到占位 0。
- 末尾 `no_aug_epochs` 轮关闭 mosaic / mixup。

### 4.3 验证 / 推理：逐图动态，jitter 恒 1.0

```
scale = min(sqrt(P/(w0*h0)), max_side/max(w0,h0), upscale_limit)
W = round(w0*scale/32)*32,  H = round(h0*scale/32)*32
```

- 验证固定 `val_batch_size=1` + 逐图动态，**与 `val.py` 走完全相同的代码路径**（同一 ckpt 的 mAP 才能复现）。
- `upscale_limit: 2.0` 防小图放大出插值伪影；`max_side: 1280` 防超长图打爆显存。
- 推理不强行放大到 `min_side`（避免无意义插值）。

### 4.4 实测规划结果（P=409600，jitter=1.0）

| 原图 | 长宽比 | 规划 (W×H) | 灰边 |
|---|---|---|---|
| 1100×320（条带） | 3.44 | 1184×352 | 0.8% |
| 800×800（正方） | 1.00 | 640×640 | 0% |
| 1920×1080（16:9） | 1.78 | 864×480 | ~1% |
| 本数据集最宽 4.4 | 4.40 | 1280×288 | 1.5% |

钳制行为（`max_side` 截断只降分辨率、不压歪长宽比）：`jitter=1.3, r=3.44 → 1280×384`；`jitter=1.3, r=4.4 → 1280×288`；`jitter=0.7, r=10 → 1280×256`。

---

## 5. 配置说明

配置单一入口 `configs/*.yaml`，命令行只做少量覆盖。默认值见 `configs/yolox_s_demo.yaml`。

| 参数 | 默认 | 含义 | 调整建议 |
|---|---|---|---|
| `device` | auto | 自动选 cuda，否则 cpu | 单卡写 `cuda:0` |
| `model.depth/width` | 0.33/0.50 | YOLOX-s 缩放系数 | 换 m/l/x 改这两项 + 换权重 |
| `data.size_mode` | dynamic | `dynamic` 按长宽比自适应；`fixed` 固定 `input_size` | 异构尺寸保持 dynamic；对比实验用 fixed |
| `data.input_size` | [960,320] | **仅 `fixed` 模式生效** | 32 的倍数 |
| `data.dynamic.target_pixels` | 409600 | 每 batch 像素预算（W×H），直接决定算力 | 内存吃紧降 307200；小目标多升 921600（≈1280×720，需同步提高 `max_side`） |
| `data.dynamic.jitter` | [0.7,1.3] | 像素预算抖动区间，替代固定多尺度 | 关掉写 [1.0,1.0] |
| `data.dynamic.max_side` | 1280 | 单边上限，防超长图爆显存 | 1080p 及以下留 1280；4K 图升 1920（32 的倍数） |
| `data.dynamic.min_side` | 256 | 单边下限，防小图被压到无意义尺寸 | 32 的倍数 |
| `data.dynamic.sort_jitter` | 0.15 | 分桶排序扰动强度 | 0=严格分桶（padding 最少但 loss 波动大），0.3=混桶多 |
| `data.dynamic.upscale_limit` | 2.0 | 推理最大放大倍数 | 小目标密集可提到 3.0 |
| `data.mosaic_prob` | 0.5 | 4 图拼贴概率 | 小目标多可 0.7；字符类 0.3–0.5 |
| `data.mixup_prob` | 0.0 | 两图混合概率 | 一般保持 0 |
| `data.degrees` | 0.0 | 随机旋转角度 | 有方向语义时保持 0 |
| `data.flip_prob` | 0.0 | 水平翻转概率 | 文字/字符**必须 0** |
| `data.scale` / `translate` / `hsv_prob` | [0.8,1.2] / 0.05 / 0.3 | 仿射与色彩抖动强度 | 字符场景别调大 |
| `data.num_workers` | 4 | DataLoader worker 数 | Windows 每 epoch 重建，CPU 训练 4 合适 |
| `data.cache_images` | false | 是否把图片缓存在内存 | 数据小、IO 慢时开 |
| `train.epochs` | 100 | 总轮数 | 改 `configs/yolox_s_template.yaml`（`configs/TEST.yaml` 每次 `train.bat` 会被重新生成覆盖）；临时改加 `--epochs 200` |
| `train.batch_size` | 4 | 每批图数 | 内存够可 8；OOM 降 2 |
| `train.basic_lr_per_img` | 1.5625e-4 | 每张图基准 lr | 总 lr = 该值 × batch，改 batch 不必改它 |
| `train.warmup_epochs` | 5 | 线性 warmup 轮数 | 小数据集 3–5 |
| `train.lr_scheduler` | cosine | `cosine` / `const` | 短训排障先用 const |
| `train.min_lr_ratio` | 0.05 | cosine 终点比例 | 默认即可 |
| `train.val_batch_size` | 1 | 验证批大小 | **不建议改**，改大会使 mAP 复现性失效 |
| `train.no_aug_epochs` | 15 | 末尾关增强轮数 | 总 epoch 的 10–15% |
| `train.ema` / `ema_decay` | true / 0.9998 | EMA 权重 | 验证/推理一律用 EMA |
| `train.clip_grad` | 10.0 | 梯度范数上限 | **别设 0.1**：实测梯度范数 20~200，0.1 会把每步更新压掉两个数量级 |
| `train.eval_interval` | 5 | 每几轮验证 | CPU 慢可设 10 |
| `train.pretrained` | coco | `coco` / `none` / 本地 `.pth` | 换数据集仍建议 coco |
| `train.iou_loss` | iou | `iou` / `giou` | 默认即可 |
| `test.conf_thre` | 0.25 | 推理置信度阈值 | 召回不足降 0.15 |
| `test.nms_thre` | 0.45 | NMS IoU 阈值 | 密集目标升高 |
| `test.max_dets` | 500 | 每图每类保留的最大检测数（mAP 报告用） | 与 pycocotools 对账时双方都设 **100** |
| `test.test_size` | [960,320] | **仅 `size_mode=fixed` 生效** | dynamic 下推理逐图动态 |

`seed`、`model.act/strides`、`data.keep_ratio` 等低频项以 yaml 内联注释为准。

### CLI 参数

| 参数 | 适用脚本 | 必填 | 说明 |
|---|---|---|---|
| `-f` / `--config` | 全部 | 是 | 配置文件路径，默认 `configs/yolox_s_demo.yaml` |
| `--exp-name` | train | 否 | 覆盖 `exp_name`，输出到 `workdirs/<exp-name>/` |
| `--max-iters` | train | 否 | 截断总迭代（冒烟用），不改变 epoch 语义 |
| `--epochs` | train | 否 | 覆盖 `train.epochs`（总轮数），不改配置文件也能调 |
| `--resume` | train | 否 | 从 ckpt 续训，恢复 optimizer / EMA / epoch / lr |
| `--ckpt` | val / infer / infer_dir / export_onnx | 是 | 权重路径（推理脚本也可传 `.onnx`） |
| `--source` | infer / infer_dir | 是 | 单图路径或目录 |
| `--out` | infer / infer_dir / export_onnx | 否 | 输出目录或文件 |
| `--recursive` | infer_dir | 否 | 递归遍历子目录 |
| `--vis` | check_dataset | 否 | 输出 N 张标注可视化抽查图（0 = 不输出） |
| `--size-plan` | check_dataset | 否 | 只打印每 batch 的 (W,H) 与灰边占比 |
| `--sizes` | check_model | 否 | 覆盖自检尺寸，形如 `352x1184,640x640` |
| `--src` / `--dst` | prepare_dataset | 是 | 原始目录 / 目标数据集目录 |
| `--val-ratio` / `--seed` | prepare_dataset | 否 | 默认 0.2 / 0；划分以文件名哈希为准，seed 仅保留 |
| `--device` | train / val / infer / infer_dir | 否 | 覆盖 `device`（auto / cpu / cuda:0） |
| `--max-dets` | val | 否 | 覆盖 `test.max_dets`（对账用 100） |

---

## 6. 输出物

```
workdirs/<exp_name>/
├── last_ckpt.pth       # 每 epoch 覆盖（model / ema / model_for_infer / optimizer / ema_num_updates / epoch / best_map / cfg）
├── best_ckpt.pth       # mAP50-95 最优（用 EMA 权重评估，model_for_infer 即该权重）
├── train.log           # 控制台同款日志
├── events/             # TensorBoard：$PY -m tensorboard.main --logdir workdirs/<exp>/events
├── metrics.csv         # epoch, mAP50, mAP50-95, lr, loss, val_loss, grad_norm（每次评估一行）
├── metrics.jsonl       # 结构化指标（看板/静态报告数据源，每 10 iter 一条）
├── 训练看板.html        # 训练结束后自动生成的单文件看板（离线可开）
├── val_report.json     # mAP50 / mAP50-95 / 每类 AP / P / R / zero_gt_classes
├── dataset_check/      # check_dataset.py --vis 的抽查图
└── pred_val/           # infer_dir.py 的 vis/ 与 detections.csv
```

**指标口径**（自写 numpy 实现，不依赖 pycocotools）：

- 每图每类先按分数降序取前 `max_dets`；IoU≥阈值且未被占用的 GT 记 TP，否则 FP。
- **AP 全局排序**：把 val 集所有检测按 score 全局降序累加 TP/FP 再插值，不是"逐图算 AP 再平均"。
- 101 点召回插值；`mAP@0.5`、`mAP@0.5:0.95`（0.5→0.95 步长 0.05 共 10 档）。
- **0 GT 类**：AP 记 `null`、不计入分母，在 `zero_gt_classes` 单列（当前 val 中 `A` 为 0 GT）。
- 已与 pycocotools 2.0.11 在同一份预测、`maxDets=100` 上对账：**ΔmAP50 = ΔmAP = 0.00000**。

---

## 7. 换自定义数据集

**推荐：什么都不用手改。**

```bat
train.bat MyData          :: 读取 MyData\{img,label,classes.txt}
```

`train.bat` 会自动完成 8:2 划分、写出清单，并从模板生成 `configs/MyData.yaml`
（`data.class_names: auto`，类别全程以 `MyData/classes.txt` 为准）。换数据只换目录，配置不用碰。

**手工配置时**（沿用 `datasets/` 旧结构）：

**必改 2 处**：`data.train_ann`、`data.val_ann`
**建议改 2 处**：`data.format`（标注不是 VOC 时）、`exp_name`（不改会覆盖同名实验）

```bash
# ① 数据放成 datasets/my/ 结构（或用 prepare_dataset.py 从"图+xml 同目录"自动整理）
# ② 复制模板，改上面几项
cp configs/yolox_s_template.yaml configs/my.yaml
# ③ 直接训练
$PY scripts/train.py -f configs/my.yaml
```

`class_names` 三种写法：

| 写法 | 行为 |
|---|---|
| `auto`（推荐） | 从 `data.dataset_dir/classes.txt`（或 `data.classes_file`）读，**行序即类别编号** |
| 显式列表 | 严格按列表顺序；标注里出现列表外类名**直接报错并列出文件名**（避免静默丢框） |
| `null` / 缺省 | 能找到 `classes.txt` 就用它，否则从标注收集并排序（`0..9, A, B, C, S, T, Z`），仅作兼容 |

`num_classes` 一律由 `len(class_names)` 推导，不手填；`classes.txt` 改一行，模型头自动跟着变。

---

## 8. ONNX 导出与使用

```bash
$PY scripts/export_onnx.py -f configs/yolox_s_demo.yaml --ckpt workdirs/yolox_s_demo/best_ckpt.pth
```

- `opset=12`，dynamic axes = **batch + H + W** → 一个模型吃任意 32 倍数尺寸。
- 导出后自动用 **640×640 / 1184×352 / 864×480** 三档校验，`max|Δ| < 1e-3` 才 PASS（实测 6.1e-05）。
- 导出的图输出**未解码**的 `(B, N, 5+nc)`（obj/cls 已 sigmoid）；解码（网格偏移 + `exp(wh)*stride`）在 `yoloxs/utils/boxes.py:decode_outputs` 中，`Predictor` 走同一路径。
- 推理脚本可直接吃 onnx：`--ckpt workdirs/<exp>/model.onnx`（自动切 onnxruntime 后端）。

---

## 9. 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| `COCO 预训练权重下载失败` | 内网 / 证书 / 官方域名不可达 | `pretrained: coco` 会按「`YOLOX_PRETRAINED_URL` → 官方 → `ghfast.top`/`gh-proxy.com`/`ghproxy.net` 镜像」顺序自动回退（本机实测官方域名不通、**ghfast.top 可用 ~220KB/s**）。仍失败时手动下载 [yolox_s.pth](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth)（或用 `https://ghfast.top/<该URL>`）放到 `weights/yolox_s.pth`；也可设 `train.pretrained: none`。下载失败时程序会**告警并退回随机初始化继续训练**（效果明显变差） |
| `标注类名 xxx 不在 data.class_names 中`（附文件名） | 类名大小写/拼写不一致 | 改 class_names，或置 null 让其自动收集；改名后重跑 `check_dataset.py` |
| `读图失败（路径或编码问题）` | 中文路径 | 已统一 `imread_unicode`（`np.fromfile + cv2.imdecode`），若仍报错检查文件是否损坏 |
| `清单文件不存在` | 没跑 prepare_dataset | 先跑 `prepare_dataset.py`，或把 `data.train_ann` 指到已有清单 |
| 训练 OOM / 内存不足 | `target_pixels` 或 batch 太大 | 降 `batch_size` 到 2；降 `target_pixels` 到 307200 |
| 灰边过多（`--size-plan` 报 >10%） | `sort_jitter` 太大导致混桶 | 调小 `sort_jitter`（0 为严格分桶）；宽条带多时把 `max_side` 提到 1536 |
| 极端长宽比（>10:1） | 规划时 r 被截断到 [0.1, 10] | 剩余用 padding 吸收；建议 `target_pixels`/`max_side` 一起提 |
| 无 GPU 训练太慢 | CPU 单机 | 用 `--max-iters` 冒烟；正式训练可后台跑；`eval_interval` 调 10 |
| `mAP 全 0` | ckpt 只训了少量 iter / 随机初始化 | 需要完整训练（见 §9 验收清单）；冒烟 ckpt 只用于验证链路 |
| ONNX 校验 `anchor 数不一致` | 输入尺寸不是 32 倍数 | 所有尺寸必须 32 倍数且 `min(H,W) >= 32` |
| 看板 `127.0.0.1:8080` 打不开 | 训练没在跑（看板随训练启停）；或 8080 被别的程序占用后自动顺延了端口 | 看训练控制台 `[看板] 本机 :` 那行的实际端口；确认已装 fastapi/uvicorn/psutil；日志在 `workdirs/<exp>/dashboard.log` |
| `PytorchStreamReader failed reading zip archive` | 预训练权重**下载被截断**（旧版只校验 ≥50MB，62MB 的半截文件也会被当成可用） | 删除 `weights/yolox_s.pth` 重跑训练即可，新版会先做 zip 结构校验、自动重下；也可手动下载放到该路径 |
| `权重文件损坏或下载不完整` | 同上，新版在加载时给出的明确提示 | 同上；自己拷贝的 ckpt 请重新拷贝并核对大小 |

---

## 10. 目录结构

```
E:/yolox/
├── train.bat           # 一键：读数据集 → 8:2 划分 → 生成配置 → 训练
├── TEST/               # 固定结构数据集：img/ + label/ + classes.txt（类别唯一来源）
├── configs/            # *.yaml；TEST.yaml 由 split_dataset.py 生成（勿手改）
├── datasets/           # 清单与统计（train.txt / val.txt / split.json / demo）
├── weights/            # 预训练权重缓存（不入库）
├── workdirs/           # 训练输出（不入库）
├── yoloxs/
│   ├── config.py       # yaml 加载 + 启动校验 + 从 classes.txt 解析类别
│   ├── core/           # 【移植】blocks / darknet / pafpn / head / yolox
│   ├── loss/           # 【移植+裁剪】iou_loss / simota / yolox_loss
│   ├── data/           # dataset / sizing / sampler / transforms / collate / build
│   ├── utils/          # boxes / ema / metric / checkpoint / visualize / logger / image / recorder / dashboard
│   └── engine/         # trainer / evaluator / predictor
├── web/dashboard.html  # 训练实时看板单页（零 CDN 依赖）
├── scripts/            # split_dataset / prepare_dataset / check_dataset / check_model / train / val / infer / infer_dir / export_onnx / serve_dashboard / make_report
├── docs/开发文档.md
└── 测试图片/            # 原始 jpg+xml（prepare_dataset.py 的输入源，原样保留）
```

---

## 11. 训练看板：实时看板 + 训练完成后的单文件报告

分两段：**训练中**看局域网实时看板（**训练一启动就自动拉起，不用另开终端**）；**训练结束后**实时服务 45 秒后自动关闭，同时在训练输出目录生成一个**可独立打开的单文件 `训练看板.html`**。

```bash
PY="C:/Users/SSFF/AppData/Local/Programs/Python/Python310/python.exe"
cd /e/yolox

$PY -m pip install -r requirements.txt          # 首次：fastapi / uvicorn / psutil

# 训练即看板（train.bat 同理，跑起来就自动起看板）
$PY scripts/train.py -f configs/TEST.yaml
```

训练启动后控制台直接打印地址（不用再手动跑 `serve_dashboard.py`）：

```
[看板] 实时看板已启动（训练结束后 45s 自动关闭）
[看板] 本机  : http://127.0.0.1:8080/?exp=TEST
[看板] 局域网: http://192.168.0.210:8080/?exp=TEST
[看板] 不想开看板：训练时加 --no-dashboard（或配置 train.dashboard: false）
```

- 8080 被别的程序占用 → 自动顺延 8081/8082…；占用者本身就是看板 → 直接复用，不起第二个进程。
- `--dashboard-port 8099` 换起始端口；`--no-dashboard` 完全不开（配置里 `train.dashboard: false` 等效）。
- 看板是**独立子进程**（`scripts/serve_dashboard.py`），崩了不影响训练；日志在 `workdirs/<exp>/dashboard.log`。
- 看历史实验 / 加访问口令仍可手动起：`$PY scripts/serve_dashboard.py --exp <exp> --port 8080 --keep-alive --token mytoken`。

```bash
# 训练结束后（Trainer 已自动生成，这里用于给历史实验补做）
$PY scripts/make_report.py --exp yolox_s_demo               # → workdirs/yolox_s_demo/训练看板.html
$PY scripts/make_report.py --all                            # 每个实验各生成一份
```

**训练结束后自动切换**：服务检测到 `finished / failed / killed` 后，45 秒（`--exit-after`）关闭实时服务，页面顶部会显示绿色横幅提示静态报告路径；报告由 `Trainer` 在训练收尾时写入 `workdirs/<exp>/训练看板.html`（失败也会生成，便于排查）。想一直挂着看历史就加 `--keep-alive`。

`训练看板.html` 是**完全自包含**的（CSS、SVG 图表与悬停交互的少量内联 JS 全部内联，无 CDN / 外部请求），双击 `file://` 即可打开，内容包括：

- 轮次主视觉：页面顶部以整页最大字号展示 **训练轮次（已完成 / 计划）**，并附完成迭代与训练耗时
- 概览 KPI：最佳 mAP@0.5 / mAP@0.5:0.95、最佳轮次、最终损失
- 曲线：损失 total、iou / obj / cls **三条独立坐标轴**、验证 mAP（按 epoch）
- 图表交互（实时看板与单文件报告一致）：每个实际数据点都有圆点标记（间距不足 16px 才抽样，
  首尾与拐点必留）；鼠标移到曲线附近即吸附到最近轮次，显示竖向参考线 + 放大高亮 + 浮层
  「epoch / iter、各序列数值、相对上一点的变化量」
- 长训练不糊：折线用 **LTTB 降采样**到「每像素约 2 点」（尖峰/拐点保留，悬停仍用全量数据）；
  x 轴刻度**自适应**（按宽度定个数、1/2/5 步长、挤不下自动跳过、末端必留），几千个 iter 也不会成团
- 表格：每类 AP（含条形图）、每次验证的 P/R、每轮耗时与平均 loss（最后 15 轮）
- 训练配置、异常提示（失败/中断/无验证记录）、运行日志（折叠，最后 200 行）

**数据来源**（全部只读，训练进程只负责追加写）：

| 文件 | 写入方 | 频率 | 用途 |
|---|---|---|---|
| `workdirs/<exp>/metrics.jsonl` | `yoloxs/utils/recorder.py` | 每 `print_interval`（10 iter） | 曲线、进度、ETA、心跳、异常、静态报告 |
| `workdirs/<exp>/train.log` | `Logger` | 每 10 iter | 日志面板 / 报告内联 |
| `workdirs/<exp>/metrics.csv` | trainer | 每次评估 | 与看板互为校验 |
| `workdirs/<exp>/run.pid` | recorder | 启动一次 | 判断进程是否存活 |
| `workdirs/<exp>/训练看板.html` | `utils/report.py` | 训练结束一次 | 离线单文件报告 |

同名实验的隔离规则：**全新训练**（不带 `--resume`）会把上一次的 `metrics.jsonl` 备份成
`metrics.prev.jsonl` 并清空 `events/`，本轮曲线从 0 开始 —— 否则两次训练的 `global_iter` 都从 0 起，
图表会按文件顺序连成「先降后升」的假曲线。**续训**（`--resume`）则继续追加，曲线保持连续。

**异常判定**（服务端算好再下发，也会写进静态报告）：loss 出现 NaN/Inf → 红；`loss > 近 50 条中位数 3 倍` → 橙；心跳超过 `max(120s, 4×print_interval)` 无更新 → 红「疑似卡住」；记录为 running 但 PID 已消失 → 红「已退出」；mAP 连续 3 次评估不升 → 橙。

**注意**：

- `--host 0.0.0.0` 表示局域网可访问，**不鉴权就同网段可见**，建议加 `--token`；不要映射到公网，远程看用 SSH 隧道。
- Windows 首次访问若被拦，放行入站端口即可（管理员 PowerShell）：
  `New-NetFirewallRule -DisplayName "train-dash" -Direction Inbound -LocalPort 8080 -Protocol TCP -Action Allow`
- 端口占用：换 `--port 8081`。
- 页面 `?static=1` 为单帧快照（不建 SSE），用于截图/嵌入；正常访问是实时推送，断线自动重连。
- 看板重启不影响训练；训练重启后刷新页面即可（服务按文件增量读）。
- `--max-iters` 冒烟跑时，ETA/进度按截断后的总步数计算（报告同样按截断计算）。

---

## 12. 许可

- 移植部分来自 [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)（Apache-2.0），修改范围见 `LICENSE-NOTICE.md`。
- 预训练权重下载自官方 Release `0.1.1rc0/yolox_s.pth`，仅用于迁移学习。
