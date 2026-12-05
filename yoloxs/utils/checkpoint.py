"""权重保存 / 加载 / 续训 / 预训练对齐（§3、§4.1，D6）。

预训练规则（D6）：`pretrained: coco` 自动下载 `yolox_s.pth` 到 `weights/`；
nc≠80 时跳过 `head.cls_preds.*`（分类头维度不同，其余全部加载）。

下载支持多源回退：本机实测 `github.com` / `raw.githubusercontent.com` 不可达，
而 `ghfast.top` 等反代可用，故按「环境变量 → 官方 → 镜像」顺序逐个尝试。
可用 `YOLOX_PRETRAINED_URL` 指定自定义地址（内网 OSS、公司镜像等）。
"""

import os
import urllib.request
import zipfile
from pathlib import Path

import torch

__all__ = [
    "PROJECT_ROOT",
    "COCO_YOLOX_S_URL",
    "MIRROR_PREFIXES",
    "save_checkpoint",
    "load_checkpoint",
    "load_pretrained_weights",
    "resolve_pretrained",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COCO_YOLOX_S_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth"

# 反代前缀（`{url}` 为官方地址）；按实测可用性排序
MIRROR_PREFIXES = (
    "https://ghfast.top/{url}",
    "https://gh-proxy.com/{url}",
    "https://ghproxy.net/{url}",
)

# yolox_s.pth 实际 72,089,125 B；低于该阈值视为下载不完整
MIN_PRETRAINED_BYTES = 50 * 1024 * 1024


def _is_zip_checkpoint(path) -> bool:
    """torch>=1.6 的 .pth 是 zip 归档；能打开且有条目才算完整。

    只校验文件大小不够：连接被中途掐断时，urllib 可能不抛异常，留下一个
    60 多 MB 的「半截文件」，torch.load 时才报
    `PytorchStreamReader failed reading zip archive: failed finding central directory`。
    """
    try:
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except Exception:  # noqa: BLE001 - 任何读取异常都视为不可用
        return False


# ------------------------------------------------------------------ 保存/加载
def save_checkpoint(path, model, ema=None, optimizer=None, epoch=0, best_map=0.0, cfg=None, epochs=None, extra=None):
    """保存 ckpt。

    字段说明：
    - `model`  : 原始权重（训练中的在线模型）
    - `ema`    : EMA 权重（**评估与推理实际用的是这一份**）
    - `model_for_infer`: 即 EMA 权重；没有 EMA 时等于 `model`。下游（导出/推理/第三方）
      请优先用这个字段，避免误用未平滑的原始权重。
    - `ema_num_updates`: EMA 预热计数。必须随 ckpt 保存，否则续训时
      `d = decay*(1-exp(-0/2000)) = 0`，EMA 会被当前权重直接覆盖（动量清零）。
    - `epochs`: 该次训练的总轮数，用于续训时校验学习率计划是否被改动。
    """
    model_sd = _unwrap(model)
    ema_sd = ema.state_dict() if ema is not None else None
    state = {
        "model": model_sd,
        "ema": ema_sd,
        "model_for_infer": ema_sd if ema_sd is not None else model_sd,
        "ema_num_updates": int(getattr(ema, "num_updates", 0)) if ema is not None else 0,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "start_epoch": epoch,
        "epochs": None if epochs is None else int(epochs),
        "best_map": best_map,
        "cfg": cfg,
    }
    if extra:
        state.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))
    return path


def load_checkpoint(path, map_location="cpu"):
    """读 ckpt（含 optimizer/ema 等非张量字段，故 weights_only=False）。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"权重文件不存在: {p.resolve()}")
    return torch.load(str(p), map_location=map_location, weights_only=False)


def _unwrap(model):
    """兼容 DataParallel / 编译包装，统一去掉前缀。"""
    sd = model.state_dict()
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}


# ------------------------------------------------------------------ 预训练
def resolve_pretrained(spec, weights_dir=None):
    """把 `coco | none | 本地路径` 解析成本地 .pth 路径（或 None）。

    Raises:
        RuntimeError: coco 权重下载失败时给出明确文案（见 README「常见故障」）。
    """
    if spec is None:
        return None
    spec = str(spec).strip()
    if spec.lower() in ("", "none", "null", "false"):
        return None

    weights_dir = Path(weights_dir) if weights_dir else PROJECT_ROOT / "weights"

    if spec.lower() != "coco":
        p = Path(spec)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.is_file():
            raise RuntimeError(f"pretrained 指定的权重不存在: {p}")
        return p

    target = weights_dir / "yolox_s.pth"
    if target.is_file() and target.stat().st_size >= MIN_PRETRAINED_BYTES:
        if _is_zip_checkpoint(target):
            return target
        print(
            f"[pretrained] 发现损坏/不完整的权重（{target.stat().st_size/1e6:.1f} MB，"
            "zip 结构不完整），删除后重新下载"
        )
        target.unlink()
    elif target.is_file():
        # 上次下载中断留下的半截文件：删掉重下，别当成可用权重
        print(f"[pretrained] 发现不完整权重（{target.stat().st_size/1e6:.1f} MB），重新下载")
        target.unlink()

    target.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in _candidate_urls(COCO_YOLOX_S_URL):
        try:
            _download_file(url, target)
            return target
        except Exception as e:  # noqa: BLE001 - 网络/证书/磁盘都可能失败，继续试下一个源
            errors.append(f"  {url}\n    -> {type(e).__name__}: {e}")
            print(f"[pretrained] 该源失败，尝试下一个: {url.split('/')[2]}")

    raise RuntimeError(
        "COCO 预训练权重下载失败（已尝试官方地址与镜像，均不可用）。\n"
        f"  手动下载地址: {COCO_YOLOX_S_URL}\n"
        f"  镜像（本机实测可用）: https://ghfast.top/{COCO_YOLOX_S_URL}\n"
        f"  放置位置   : {target}\n"
        "  或设环境变量 YOLOX_PRETRAINED_URL 指向内网可达地址；\n"
        "  或把配置 train.pretrained 改成 'none' 从零训练。\n"
        "  逐源错误:\n" + "\n".join(errors)
    )


def _candidate_urls(url):
    """环境变量 → 官方 → 镜像。"""
    env = os.environ.get("YOLOX_PRETRAINED_URL", "").strip()
    urls = [env] if env else []
    urls.append(url)
    urls.extend(prefix.format(url=url) for prefix in MIRROR_PREFIXES)
    return urls


def _download_file(url, target):
    """带进度地下载到 `.part`，校验大小后原子替换；失败抛异常。"""
    tmp = target.with_name(target.name + ".part")
    print(f"[pretrained] 下载: {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 // total
                    print(f"\r[pretrained] {done/1e6:.1f}/{total/1e6:.1f} MB ({pct}%)", end="", flush=True)
        print()
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    if total and done != total:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"下载被中断（{done/1e6:.1f}/{total/1e6:.1f} MB），已丢弃半截文件")

    size = tmp.stat().st_size
    if size < MIN_PRETRAINED_BYTES:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"下载不完整（{size/1e6:.1f} MB < {MIN_PRETRAINED_BYTES/1e6:.0f} MB 阈值）")
    if not _is_zip_checkpoint(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError("下载内容不是有效的 .pth（zip 结构损坏，可能被代理替换成了错误页）")

    os.replace(tmp, target)
    print(f"[pretrained] 就绪: {target}（{size/1e6:.1f} MB）")
    return target


def _extract_state_dict(obj):
    if isinstance(obj, dict):
        for key in ("model", "ema", "state_dict"):
            v = obj.get(key)
            if isinstance(v, dict) and v:
                return v
    return obj


def load_pretrained_weights(model, ckpt_path, num_classes=None, exclude_cls_head=True):
    """加载预训练权重（shape 不匹配的 key 自动跳过）。

    Returns:
        dict(loaded=int, skipped=list[(key, reason)])
    """
    try:
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except RuntimeError as e:
        if "zip archive" in str(e) or "central directory" in str(e):
            size_mb = Path(ckpt_path).stat().st_size / 1e6 if Path(ckpt_path).is_file() else 0
            raise RuntimeError(
                f"权重文件损坏或下载不完整: {ckpt_path}（{size_mb:.1f} MB）\n"
                "  处理：删除该文件后重新运行训练，会自动重新下载；\n"
                "       若是自己拷贝的 ckpt，请重新拷贝（建议先核对大小 / md5）。"
            ) from e
        raise
    src = _extract_state_dict(raw)
    src = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in src.items()
    }

    model_sd = model.state_dict()
    nc = num_classes if num_classes is not None else getattr(model.head, "num_classes", None)
    skip_cls = exclude_cls_head and nc is not None and nc != 80

    matched, skipped = {}, []
    for k, v in src.items():
        if skip_cls and k.startswith("head.cls_preds."):
            skipped.append((k, "nc≠80，跳过分类头（D6）"))
            continue
        if k not in model_sd:
            skipped.append((k, "模型中无此 key"))
            continue
        if model_sd[k].shape != v.shape:
            skipped.append((k, f"shape 不一致 {tuple(v.shape)} vs {tuple(model_sd[k].shape)}"))
            continue
        matched[k] = v

    model.load_state_dict(matched, strict=False)
    return {"loaded": len(matched), "skipped": skipped}
