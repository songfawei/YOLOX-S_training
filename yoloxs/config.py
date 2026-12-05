"""配置加载与校验。

设计口径见开发文档 §2 D8（配置单一入口）、§5.3（num_classes 由 class_names 推导）、
§4.6.2（min_side / max_side 必须为 32 的倍数，启动时校验）。

类别来源（本版起）：`data.class_names: auto` 时从数据集的 `classes.txt` 读取，
**文件里的行序即类别编号**；不再把类名写死在配置或代码里。
"""

from collections import Counter
from pathlib import Path

import yaml

__all__ = [
    "load_config",
    "num_classes",
    "dynamic_cfg",
    "read_classes_file",
    "locate_classes_file",
    "resolve_class_names",
    "PROJECT_ROOT",
    "DEFAULTS",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# class_names 取值里表示「从数据集读」的几种写法
_CLASSES_AUTO = ("auto", "none", "")

# 缺省值只覆盖"必须有值但配置可能省略"的项，其余以 yaml 为准
DEFAULTS = {
    "device": "auto",
    "data": {
        "format": "voc",
        "size_mode": "dynamic",
        "input_size": [640, 640],
        "dynamic": {
            "target_pixels": 409600,
            "jitter": [0.7, 1.3],
            "min_side": 256,
            "max_side": 1280,
            "stride": 32,
            "sort_jitter": 0.15,
            "upscale_limit": 2.0,
        },
    },
}


def _deep_update(base: dict, override: dict) -> dict:
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


# ------------------------------------------------------------------ 类别文件
def _resolve_path(p) -> Path:
    """相对路径按项目根解析（与 cwd 无关，配置可跨机器复用）。"""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def read_classes_file(path) -> list[str]:
    """读 `classes.txt`：一行一类，**行序即类别编号**。

    忽略空行与 `#` 注释；容忍 UTF-8 BOM（Windows 记事本另存会产生）。
    重复类名直接报错：编号顺序不能有歧义。
    """
    p = _resolve_path(path)
    if not p.is_file():
        raise FileNotFoundError(f"类别文件不存在: {p}")

    names = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.lstrip("\ufeff").strip()  # 防重复 BOM（某些编辑器二次另存会留下）
        if not line or line.startswith("#"):
            continue
        names.append(line)

    if not names:
        raise ValueError(f"类别文件为空（至少要有 1 个类名）: {p}")

    dup = sorted(n for n, c in Counter(names).items() if c > 1)
    if dup:
        raise ValueError(f"类别文件有重复类名 {dup}（行序即编号，不允许重复）: {p}")
    return names


def locate_classes_file(data_cfg: dict) -> Path | None:
    """按配置定位 classes.txt：data.classes_file > data.dataset_dir/classes.txt > 清单同级 classes.txt。"""
    cf = (data_cfg or {}).get("classes_file")
    if cf:
        return _resolve_path(cf)

    dd = (data_cfg or {}).get("dataset_dir")
    if dd:
        p = _resolve_path(dd) / "classes.txt"
        if p.is_file():
            return p

    ann = (data_cfg or {}).get("train_ann")
    if ann:
        p = _resolve_path(ann).parent / "classes.txt"
        if p.is_file():
            return p
    return None


def resolve_class_names(data_cfg: dict) -> list[str] | None:
    """把 data.class_names 解析为有序类名列表；无可用来源时返回 None。

    优先级：
    1. 显式列表（旧配置兼容，写死类名的唯一合法位置）；
    2. 字符串路径（直接指向某个 classes.txt）；
    3. `auto` / null / 缺省 → data.dataset_dir 或清单同级的 classes.txt。
    """
    raw = (data_cfg or {}).get("class_names")

    if isinstance(raw, (list, tuple)):
        names = [str(x).strip() for x in raw if str(x).strip()]
        return names or None

    if isinstance(raw, str):
        s = raw.strip()
        if s and s.lower() not in _CLASSES_AUTO:
            return read_classes_file(_resolve_path(s))

    p = locate_classes_file(data_cfg or {})
    return read_classes_file(p) if p is not None else None


def _apply_class_names(cfg: dict, path: Path) -> None:
    """启动期把 class_names 落到具体列表，供模型 / 损失 / 评估直接使用。"""
    data = cfg["data"]
    raw = data.get("class_names")
    wants_auto = isinstance(raw, str) and raw.strip().lower() == "auto"

    try:
        names = resolve_class_names(data)
    except (OSError, ValueError) as e:
        raise ValueError(f"{path.name}: 读取类别失败 —— {e}") from e

    if not names:
        if wants_auto:
            raise ValueError(
                f"{path.name}: data.class_names=auto，但没找到 classes.txt。\n"
                "  约定结构：<数据集目录>/img、<数据集目录>/label、<数据集目录>/classes.txt；\n"
                "  请用 data.dataset_dir 指向该目录，或用 data.classes_file 直接指定文件。"
            )
        return  # 保持旧行为：交给数据集层从标注里收集

    dup = sorted(n for n, c in Counter(names).items() if c > 1)
    if dup:
        raise ValueError(f"{path.name}: class_names 有重复类名 {dup}（顺序即类别编号）")

    data["class_names"] = names
    found = locate_classes_file(data)
    if found is not None:
        data["classes_file"] = str(found)  # 记录实际来源，便于日志/看板追溯


def load_config(path: str | Path) -> dict:
    """读取 yaml 并做启动期校验；返回补齐默认值、类别已解析的 dict。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p.resolve()}")

    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件格式错误（顶层应为映射）: {p}")

    cfg = _deep_update(_copy(DEFAULTS), raw)
    _validate(cfg, p)
    _apply_class_names(cfg, p)
    return cfg


def _copy(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        out[k] = _copy(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)
    return out


def _validate(cfg: dict, path: Path) -> None:
    for key in ("model", "data"):
        if key not in cfg:
            raise KeyError(f"{path.name}: 缺少必填段 `{key}`")

    dyn = cfg["data"]["dynamic"]
    stride = int(dyn["stride"])
    if stride != 32:
        # 模型固定 stride 8/16/32，尺寸对齐粒度必须是 32，否则输出网格与标签对不上
        raise ValueError(f"{path.name}: data.dynamic.stride 必须是 32，当前 {stride}")

    for key in ("min_side", "max_side"):
        v = int(dyn[key])
        if v % 32 != 0:
            # §4.6.2：钳制后仍须保持 32 对齐，故上下限本身必须是 32 的倍数
            raise ValueError(f"{path.name}: data.dynamic.{key}={v} 不是 32 的倍数")
    if int(dyn["min_side"]) > int(dyn["max_side"]):
        raise ValueError(f"{path.name}: min_side 不能大于 max_side")

    size_mode = cfg["data"].get("size_mode")
    if size_mode not in ("dynamic", "fixed"):
        raise ValueError(f"{path.name}: data.size_mode 只能是 dynamic / fixed，当前 {size_mode}")
    if size_mode == "fixed":
        w, h = cfg["data"]["input_size"]
        if w % 32 or h % 32:
            raise ValueError(f"{path.name}: fixed 模式 input_size={[w, h]} 必须为 32 的倍数")

    jitter = dyn["jitter"]
    if not (0 < float(jitter[0]) <= float(jitter[1])):
        raise ValueError(f"{path.name}: data.dynamic.jitter 需满足 0 < lo <= hi，当前 {jitter}")


def num_classes(cfg: dict) -> int:
    """类别数一律由 class_names 推导（§5.3），不手填。"""
    names = (cfg.get("data") or {}).get("class_names")
    if not names:
        raise ValueError(
            "data.class_names 为空：请设 data.class_names: auto 并让 data.dataset_dir 指向含 classes.txt "
            "的数据集（推荐），或显式给出类名列表"
        )
    return len(names)


def dynamic_cfg(cfg: dict) -> dict:
    """取出动态尺寸相关配置，便于 SizePlanner 使用（§4.6.2）。"""
    return dict(cfg["data"]["dynamic"])
