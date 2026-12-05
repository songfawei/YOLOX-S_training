"""按固定结构读取数据集 → 80/20 划分 → 生成清单与训练配置。

固定结构（本版起所有训练数据统一这样放，脚本不接受其它布局）：
    <dataset>/
    ├── img/            # 图片，文件名即主键
    ├── label/          # 同名标注（VOC .xml；也接受 YOLO .txt，自动识别）
    └── classes.txt     # 一行一类，**行序即类别编号**（唯一类别来源）

产物：
    datasets/<name>/train.txt     # 每行一张图的路径（相对项目根）
    datasets/<name>/val.txt
    datasets/<name>/split.json    # 划分摘要：类别分布 / 一一对应检查结果
    configs/<name>.yaml           # 训练+测试共用配置（class_names: auto，类别仍以 classes.txt 为准）

用法：
    python scripts/split_dataset.py --dataset TEST                 # 默认 val_ratio=0.2
    python scripts/split_dataset.py --dataset TEST --val-ratio 0.15
    python scripts/split_dataset.py --dataset D:/data/TEST --strict  # 缺标直接失败，不降级
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.config import PROJECT_ROOT, load_config, read_classes_file  # noqa: E402
from yoloxs.data.dataset import IMG_EXTS, find_annotation, parse_voc  # noqa: E402

ANN_EXTS = (".xml", ".txt")
DEFAULT_TEMPLATE = PROJECT_ROOT / "configs" / "yolox_s_template.yaml"


# ------------------------------------------------------------------ 工具
def rel(p) -> str:
    """相对项目根的 posix 路径；不在项目内则用绝对路径。"""
    p = Path(p).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def stable_key(p: Path) -> str:
    """按文件名哈希排序：重跑划分结果完全一致，不依赖文件系统顺序。"""
    return hashlib.md5(p.name.encode("utf-8")).hexdigest()


def label_classes(path: Path, fmt: str, classes: list[str], id2name) -> tuple[set, int, int]:
    """返回 (该图出现的类名集合, 框数, 丢弃框数)。YOLO 的 cls 下标按 classes.txt 顺序翻译成类名。"""
    if fmt == "voc":
        _, _, boxes, names, dropped = parse_voc(path)
        return set(names), int(len(boxes)), dropped

    ids = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"{path.name}:{line_no}: YOLO 标注至少需要 5 个字段，实际为 {len(parts)} 个")
        try:
            ids.append(int(float(parts[0])))
        except ValueError as e:
            raise ValueError(f"{path.name}:{line_no}: YOLO 类下标不是有效数值: {parts[0]}") from e
    bad = sorted({i for i in ids if i < 0 or i >= len(classes)})
    if bad:
        raise ValueError(f"{path.name}: 类下标 {bad} 超出 classes.txt 的 {len(classes)} 类范围")
    return {id2name[i] for i in ids}, len(ids), 0


# ------------------------------------------------------------------ 扫描
def scan(dataset: Path, classes: list[str], strict: bool):
    """扫描 img/ 与 label/，返回 (pairs, fmt, issues)。pairs: [(img, label, 类名集合, 框数)]"""
    img_dir, lab_dir = dataset / "img", dataset / "label"
    for d in (img_dir, lab_dir):
        if not d.is_dir():
            raise SystemExit(f"数据集结构不对：缺少目录 {d}\n  约定：<dataset>/img、<dataset>/label、<dataset>/classes.txt")

    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise SystemExit(f"{img_dir} 里没有图片（支持 {'/'.join(IMG_EXTS)}）")

    labels = sorted(p for p in lab_dir.iterdir() if p.is_file() and p.suffix.lower() in ANN_EXTS)
    if not labels:
        raise SystemExit(f"{lab_dir} 里没有标注文件（.xml 或 .txt），图片与标注无法对应")

    fmt = "voc" if any(p.suffix.lower() == ".xml" for p in labels) else "yolo"
    ext = ".xml" if fmt == "voc" else ".txt"
    mixed = [p.name for p in labels if p.suffix.lower() != ext]
    if mixed:
        print(f"  [WARN] label/ 里混有其他格式标注，只按 {ext} 匹配：{mixed[:5]}")

    # 同名主键必须唯一：a.jpg 与 a.png 同时存在会指向同一个 a.xml，划分后同一张图可能出现两次
    by_stem = defaultdict(list)
    for p in imgs:
        by_stem[p.stem].append(p)
    dup_stem = {k: [p.name for p in v] for k, v in by_stem.items() if len(v) > 1}
    if dup_stem:
        raise SystemExit(f"图片主键重复（同名不同扩展名），无法与标注一一对应：{dup_stem}")

    class_set = set(classes)
    id2name = {i: n for i, n in enumerate(classes)}
    pairs, missing, unknown_owner, dropped_total = [], [], {}, 0

    for img in imgs:
        ann = lab_dir / (img.stem + ext)
        if not ann.is_file():
            missing.append(img.name)
            continue
        try:
            names, n_box, dropped = label_classes(ann, fmt, classes, id2name)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        dropped_total += dropped
        unknown = names - class_set
        if unknown:
            unknown_owner[ann.name] = sorted(unknown)
            continue
        pairs.append((img, ann, names, n_box))

    # 有标无图：不会被训练用到，但通常说明图片被移走了，提示出来
    img_stems = {p.stem for p in imgs}
    orphan = [p.name for p in labels if p.stem not in img_stems]

    if unknown_owner:
        detail = list(unknown_owner.items())[:5]
        raise SystemExit(
            "标注里出现了 classes.txt 中没有的类名，无法编号（以 classes.txt 为准）：\n"
            + "\n".join(f"  {f}: {n}" for f, n in detail)
            + (f"\n  …… 共 {len(unknown_owner)} 个文件" if len(unknown_owner) > len(detail) else "")
            + f"\n  当前 classes.txt（{len(classes)} 类）：{classes}"
        )

    if missing and strict:
        raise SystemExit(
            f"有 {len(missing)} 张图缺同名标注（--strict 下直接失败）：\n  "
            + "\n  ".join(missing[:10])
            + ("\n  ……" if len(missing) > 10 else "")
        )

    issues = {"missing_labels": missing, "orphan_labels": orphan, "dropped_boxes": dropped_total}
    return pairs, fmt, issues


# ------------------------------------------------------------------ 划分
def split_pairs(pairs, val_ratio: float, test_ratio: float = 0.0, min_val_per_class: int = 2):
    """分层划分：先保证每类在 val 至少有 `min_val_per_class` 张图，再按哈希顺序补足比例。

    两条硬约束（避免"某类在某个子集里彻底消失"）：
    - 任何一张图进入 val/test 后，**train 里该类的图数必须仍 ≥1**（否则等于把类训丢）；
    - 单张图的类数可能很多，移除时要对所有类一起判断，不能只看主类。

    返回 `(train, val, test)`，三者互斥且并集为全集；test 为空列表表示不留测试集。
    """
    n = len(pairs)
    if n < 2 or val_ratio <= 0:
        return list(range(n)), [], []

    n_val = min(n - 1, max(1, int(n * val_ratio)))
    n_test = 0
    if test_ratio > 0:
        n_test = min(n - n_val - 1, max(0, int(round(n * test_ratio))))
    order = sorted(range(n), key=lambda i: stable_key(pairs[i][0]))

    remaining = Counter()
    for _, _, names, _ in pairs:
        remaining.update(names)

    total = Counter(remaining)
    val, chosen = [], set()
    val_cover = Counter()

    def can_take(i, taken=()):
        """该图移出 train 后，是否仍有类会在 train 里归零。"""
        return not any(remaining[c] - 1 <= 0 for c in pairs[i][2])

    # ① 稀有类优先：按"全库图片数"升序，给小类补 val 覆盖
    for c in sorted(total, key=lambda k: (total[k], k)):
        target = min(min_val_per_class, max(0, total[c] - 1))  # 至少留给 train 1 张
        if target <= 0:
            continue
        for i in order:
            if val_cover[c] >= target or len(val) >= n_val:
                break
            if i in chosen or c not in pairs[i][2] or not can_take(i):
                continue
            val.append(i)
            chosen.add(i)
            for cc in pairs[i][2]:
                remaining[cc] -= 1
                val_cover[cc] += 1

    # ② 按哈希顺序补齐到目标比例
    for i in order:
        if len(val) >= n_val:
            break
        if i in chosen or not can_take(i):
            continue
        val.append(i)
        chosen.add(i)
        for c in pairs[i][2]:
            remaining[c] -= 1

    # ③ test 从剩下的图里按哈希顺序取，同样不能把 train 的某类抽空
    test = []
    for i in order:
        if len(test) >= n_test:
            break
        if i in chosen or not can_take(i):
            continue
        test.append(i)
        chosen.add(i)
        for c in pairs[i][2]:
            remaining[c] -= 1

    val_sorted = [i for i in order if i in set(val)]
    test_sorted = [i for i in order if i in set(test)]
    train = [i for i in range(n) if i not in chosen]
    return train, val_sorted, test_sorted


# ------------------------------------------------------------------ 写出
def _dump_yaml(raw: dict) -> str:
    """层级用块状、纯标量列表用行内（`[640, 640]`），生成出来的配置才好读。"""

    class Dumper(yaml.SafeDumper):
        pass

    def _seq(dumper, data):
        flat = all(not isinstance(i, (dict, list)) for i in data)
        return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flat)

    Dumper.add_representer(list, _seq)
    return yaml.dump(
        raw, Dumper=Dumper, allow_unicode=True, sort_keys=False,
        default_flow_style=False, width=120, indent=2,
    )


# 每次重新生成都要以本次扫描结果为准的键；其余键（增强强度、尺寸策略、超参）保留手改值
SOURCE_KEYS = ("format", "dataset_dir", "classes_file", "train_ann", "val_ann", "class_names")


def _merge_keep_tuned(generated: dict, old_path: Path) -> tuple[dict, bool]:
    """把已存在配置里手改过的段落合并回来，返回 (合并后配置, 是否保留了手改值)。

    覆盖规则：
    - `data` 段里 SOURCE_KEYS 这 6 个键以本次扫描结果为准（路径必须跟着数据走）；
    - `data` 其余键（mosaic_prob / cache_images / 尺寸策略…）与 `model` / `train` / `test`
      整段、以及其它顶层标量（seed / device）保留旧文件里的值。

    这样超参一旦调过，就不会被下一次 train.bat 的重新划分静默还原。
    """
    if not old_path.is_file():
        return generated, False
    try:
        old = yaml.safe_load(old_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise SystemExit(f"现有配置无法解析，已停止生成以避免覆盖: {old_path}\n  {e}") from e
    if not isinstance(old, dict):
        raise SystemExit(f"现有配置顶层必须是映射，已停止生成以避免覆盖: {old_path}")

    kept = False
    for sec in ("model", "train", "test"):
        if isinstance(old.get(sec), dict) and old[sec]:
            generated.setdefault(sec, {})
            generated[sec].update(old[sec])
            kept = True

    old_data = old.get("data")
    if isinstance(old_data, dict):
        for k, v in old_data.items():
            if k in SOURCE_KEYS:
                continue
            generated["data"][k] = v
            kept = True

    for k, v in old.items():
        if k in ("exp_name", "data", "model", "train", "test"):
            continue
        generated[k] = v

    return generated, kept


def write_config(template: Path, cfg_path: Path, ctx: dict) -> bool:
    if not template.is_file():
        raise SystemExit(f"配置模板不存在: {template}")

    raw = yaml.safe_load(template.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or "data" not in raw:
        raise SystemExit(f"配置模板格式不对（需含 data 段）: {template}")

    raw, kept = _merge_keep_tuned(raw, cfg_path)

    raw["exp_name"] = ctx["name"]
    data = raw["data"]
    data["format"] = ctx["fmt"]
    data["dataset_dir"] = rel(ctx["dataset"])
    data["classes_file"] = rel(ctx["classes_file"])
    data["train_ann"] = rel(ctx["train_txt"])
    data["val_ann"] = rel(ctx["val_txt"])
    data["class_names"] = "auto"  # 类别仍以 classes.txt 为准，配置里不写死
    if ctx.get("test_txt"):
        data["test_ann"] = rel(ctx["test_txt"])
    else:
        data.pop("test_ann", None)

    # 数据来源相关的键放最前面，打开配置一眼能看到数据从哪来
    head_keys = ("format", "dataset_dir", "classes_file", "train_ann", "val_ann", "test_ann", "class_names")
    ordered = {k: data[k] for k in head_keys if k in data}
    ordered.update({k: v for k, v in data.items() if k not in ordered})
    raw["data"] = ordered

    split_desc = f"{ctx['n_train']} train / {ctx['n_val']} val"
    if ctx.get("n_test"):
        split_desc += f" / {ctx['n_test']} test"
    header = (
        "# 自动生成：data 段的数据来源键（format/dataset_dir/classes_file/*_ann）每次都会被覆盖，\n"
        "#   其余键与 model/train/test 段的手改值会被保留（scripts/split_dataset.py 负责合并）\n"
        f"# 数据集 {ctx['name']}：{split_desc}"
        f"（val_ratio={ctx['val_ratio']:g}，分层 + 按文件名哈希稳定划分）\n"
        f"# 类别 {len(ctx['classes'])} 个，来源 {rel(ctx['classes_file'])}（行序即编号）\n"
        f"# 重新生成：python scripts/split_dataset.py --dataset {ctx['name']}\n"
    )
    body = _dump_yaml(raw)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(header + body, encoding="utf-8")
    return kept


def main():
    ap = argparse.ArgumentParser(description="固定结构数据集 → 80/20 划分 + 清单 + 训练配置")
    ap.add_argument("--dataset", default="TEST", help="数据集目录（含 img/ label/ classes.txt），默认 TEST")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例，默认 0.2（8:2）")
    ap.add_argument("--test-ratio", type=float, default=0.0, help="独立测试集比例（从 train 里再切，默认 0=不留）")
    ap.add_argument(
        "--min-val-per-class",
        type=int,
        default=2,
        help="每类在 val 至少几张图（小类优先补，默认 2；该类的图总数不足时自动下调）",
    )
    ap.add_argument("--out-dir", default="", help="清单输出目录，默认 datasets/<name>")
    ap.add_argument("--config", default="", help="生成的配置路径，默认 configs/<name>.yaml")
    ap.add_argument("--exp-name", default="", help="实验名，默认取数据集目录名")
    ap.add_argument("--template", default=str(DEFAULT_TEMPLATE), help="配置模板")
    ap.add_argument("--strict", action="store_true", help="缺同名标注时直接失败（默认是剔除并告警）")
    args = ap.parse_args()

    if not (0 <= args.val_ratio < 1):
        raise SystemExit(f"--val-ratio 必须在 [0, 1) 内，当前 {args.val_ratio}")
    if not (0 <= args.test_ratio < 1):
        raise SystemExit(f"--test-ratio 必须在 [0, 1) 内，当前 {args.test_ratio}")
    if args.val_ratio + args.test_ratio >= 0.9:
        raise SystemExit(
            f"val_ratio({args.val_ratio:g}) + test_ratio({args.test_ratio:g}) 过大，训练集不够：请控制在 0.9 以内"
        )

    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = PROJECT_ROOT / dataset
    if not dataset.is_dir():
        raise SystemExit(f"数据集目录不存在: {dataset}")

    name = args.exp_name or dataset.name
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "datasets" / name)
    out_dir = out_dir if out_dir.is_absolute() else (PROJECT_ROOT / out_dir)
    cfg_path = Path(args.config) if args.config else (PROJECT_ROOT / "configs" / f"{name}.yaml")
    cfg_path = cfg_path if cfg_path.is_absolute() else (PROJECT_ROOT / cfg_path)

    classes_file = dataset / "classes.txt"
    classes = read_classes_file(classes_file)

    print(f"[1/3] 扫描数据集 {rel(dataset)}")
    pairs, fmt, issues = scan(dataset, classes, args.strict)
    n_img = len(pairs) + len(issues["missing_labels"])
    print(f"  图片 {n_img} | 可用（图+标齐全）{len(pairs)} | 标注格式 {fmt.upper()} | 类别 {len(classes)}（{rel(classes_file)}）")
    if issues["missing_labels"]:
        print(f"  [WARN] 缺同名标注、已剔除 {len(issues['missing_labels'])} 张：{issues['missing_labels'][:8]}")
    if issues["orphan_labels"]:
        print(f"  [WARN] 有标无图、未参与划分 {len(issues['orphan_labels'])} 个：{issues['orphan_labels'][:8]}")
    if issues["dropped_boxes"]:
        print(f"  [WARN] 解析时丢弃退化框 {issues['dropped_boxes']} 个（宽或高 ≤1px）")

    if len(pairs) < 2:
        raise SystemExit("可用样本不足 2 张，无法划分训练/验证集")

    train_idx, val_idx, test_idx = split_pairs(
        pairs, args.val_ratio, args.test_ratio, max(1, args.min_val_per_class)
    )
    desc = f"train {len(train_idx)} / val {len(val_idx)}"
    if test_idx:
        desc += f" / test {len(test_idx)}"
    print(f"[2/3] 划分（val_ratio={args.val_ratio:g}，分层 + 文件名哈希稳定）：{desc}")

    # 清单：只写图片路径，标注由同名规则定位（img/ ↔ label/）
    out_dir.mkdir(parents=True, exist_ok=True)
    train_txt, val_txt, test_txt = out_dir / "train.txt", out_dir / "val.txt", out_dir / "test.txt"
    for path, idxs in ((train_txt, train_idx), (val_txt, val_idx)):
        path.write_text("".join(rel(pairs[i][0]) + "\n" for i in idxs), encoding="utf-8")
    if test_idx:
        test_txt.write_text("".join(rel(pairs[i][0]) + "\n" for i in test_idx), encoding="utf-8")
    elif test_txt.exists():
        # 上轮留过 test、这轮不留了：删掉旧清单，避免配置继续指向它
        test_txt.unlink()
        print(f"  [INFO] 本次未留测试集，已移除旧清单 {rel(test_txt)}")

    # 端到端校验：训练读取用的 find_annotation 必须能定位到每张图的标注
    unresolved = [
        pairs[i][0].name for i in train_idx + val_idx + test_idx if find_annotation(pairs[i][0], fmt) is None
    ]
    if unresolved:
        raise SystemExit(f"清单里有 {len(unresolved)} 张图找不到标注（不应发生）：{unresolved[:5]}")

    cls_all = Counter()
    cls_train = Counter()
    cls_val = Counter()
    cls_test = Counter()
    for i in range(len(pairs)):
        cls_all.update(pairs[i][2])
    for i in train_idx:
        cls_train.update(pairs[i][2])
    for i in val_idx:
        cls_val.update(pairs[i][2])
    for i in test_idx:
        cls_test.update(pairs[i][2])

    summary = {
        "dataset": rel(dataset),
        "classes_file": rel(classes_file),
        "classes": classes,
        "format": fmt,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "min_val_per_class": args.min_val_per_class,
        "num_images": len(pairs),
        "num_train": len(train_idx),
        "num_val": len(val_idx),
        "num_test": len(test_idx),
        "num_boxes": int(sum(pairs[i][3] for i in range(len(pairs)))),
        "class_images": {c: int(cls_all.get(c, 0)) for c in classes},
        "class_images_train": {c: int(cls_train.get(c, 0)) for c in classes},
        "class_images_val": {c: int(cls_val.get(c, 0)) for c in classes},
        "class_images_test": {c: int(cls_test.get(c, 0)) for c in classes},
        "missing_labels": issues["missing_labels"],
        "orphan_labels": issues["orphan_labels"],
        "dropped_boxes": issues["dropped_boxes"],
        "split": {
            "train": [rel(pairs[i][0]) for i in train_idx],
            "val": [rel(pairs[i][0]) for i in val_idx],
            "test": [rel(pairs[i][0]) for i in test_idx],
        },
        "layout": "dataset/img + dataset/label + dataset/classes.txt",
    }
    (out_dir / "split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    kept = write_config(
        Path(args.template),
        cfg_path,
        {
            "name": name,
            "dataset": dataset,
            "classes_file": classes_file,
            "train_txt": train_txt,
            "val_txt": val_txt,
            "test_txt": test_txt if test_idx else None,
            "classes": classes,
            "fmt": fmt,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
            "val_ratio": args.val_ratio,
        },
    )

    print(f"[3/3] 写出清单与配置")
    print(f"  {rel(train_txt)}")
    print(f"  {rel(val_txt)}")
    if test_idx:
        print(f"  {rel(test_txt)}")
    print(f"  {rel(out_dir / 'split.json')}")
    print(f"  {rel(cfg_path)}（class_names: auto → {rel(classes_file)}）")
    if kept:
        print("  [INFO] 已保留该配置里手改过的 train / model / test 段与 data 增强参数（只更新数据来源键）")

    # 生成即验证：配置能被 load_config 正常解析，类别数/清单路径都对得上
    cfg = load_config(cfg_path)
    names = cfg["data"]["class_names"]
    if names != classes:
        raise SystemExit(f"生成的配置类别与 classes.txt 不一致：{names} vs {classes}")
    ann_keys = ["train_ann", "val_ann"] + (["test_ann"] if test_idx else [])
    for key in ann_keys:
        if not (PROJECT_ROOT / cfg["data"][key]).is_file():
            raise SystemExit(f"生成的配置里 data.{key} 指向不存在的文件: {cfg['data'][key]}")
    print(f"  校验通过：config 可加载，num_classes={len(names)}，清单文件均存在")

    print("\n类别分布（图片数 train / val / test）：")
    width = max(len(c) for c in classes)
    thin = []
    for c in classes:
        tr, va, te = int(cls_train.get(c, 0)), int(cls_val.get(c, 0)), int(cls_test.get(c, 0))
        flag = ""
        if va == 0:
            flag = "  <- val 无该类（AP 记 null）"
        elif 0 < va < args.min_val_per_class:
            flag = "  <- val 覆盖偏少"
        if tr and va < args.min_val_per_class:
            thin.append(c)
        print(f"  {c:>{width}}  {tr:>4} / {va:<4}/ {te:<4}{flag}")

    zero_train = [c for c in classes if cls_train.get(c, 0) == 0]
    if zero_train:
        print(f"\n[WARN] 训练集没有这些类的样本（会被当成背景，AP 无意义）：{zero_train}")
    if thin:
        print(
            f"[WARN] 这些类在 val 不足 {args.min_val_per_class} 张图，单类 AP 方差会很大，"
            f"建议补数据或换 --min-val-per-class：{thin}"
        )
    print("\n完成：可直接训练 →  python scripts/train.py -f " + rel(cfg_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
