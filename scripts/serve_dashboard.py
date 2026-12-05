"""训练实时看板服务（**只读**，局域网可访问）。

设计：
- 独立进程，只读 `workdirs/<exp>/` 下的 `metrics.jsonl` / `train.log` / `*.pth`，不碰训练进程；
- 单页前端 `web/dashboard.html`（零外部 CDN 依赖，离线局域网也能打开）；
- SSE 每秒推送「状态 + 增量指标 + 增量日志」，前端断线自动重连；
- 状态/异常在服务端判定：进程是否存活、心跳年龄、loss 非有限、loss 突增、mAP 停滞。

用法（Git Bash）：
    $PY scripts/serve_dashboard.py                      # 0.0.0.0:8080，自动选最新实验
    $PY scripts/serve_dashboard.py --exp yolox_s_demo --port 8080
    $PY scripts/serve_dashboard.py --token mytoken       # 局域网加个口令（只读也建议加）
"""

import argparse
import asyncio
import json
import socket
import sys
import threading
import time
from pathlib import Path

import psutil
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yoloxs.utils.checkpoint import PROJECT_ROOT  # noqa: E402
from yoloxs.utils.report import REPORT_NAME, build_static_report  # noqa: E402

WORKDIRS = PROJECT_ROOT / "workdirs"
WEB_PAGE = PROJECT_ROOT / "web" / "dashboard.html"

app = FastAPI(title="YOLOX 训练看板", docs_url=None, redoc_url=None)
STATE = {"token": "", "interval": 1.5}

_metrics_cache = {}
_gpu_ready = None
_cpu_cache = {"sample": None, "ts": 0.0, "value": 0.0}
_proc_cache = {}


# --------------------------------------------------------------------- 工具
def _check_token(token):
    if STATE["token"] and token != STATE["token"]:
        raise HTTPException(status_code=401, detail="token 不正确")


def lan_ips():
    ips = set()
    try:
        for addrs in psutil.net_if_addrs().values():
            for a in addrs:
                if a.family == socket.AF_INET and not a.address.startswith("127."):
                    ips.add(a.address)
    except Exception:  # noqa: BLE001 - 取网卡失败不影响启动
        pass
    return sorted(ips)


def list_experiments():
    if not WORKDIRS.is_dir():
        return []
    out = []
    for d in WORKDIRS.iterdir():
        if not d.is_dir():
            continue
        has_metrics = (d / "metrics.jsonl").is_file()
        has_log = (d / "train.log").is_file()
        if not (has_metrics or has_log):
            continue
        out.append(
            {
                "name": d.name,
                "mtime": round(d.stat().st_mtime, 1),
                "has_metrics": has_metrics,
                "has_ckpt": (d / "last_ckpt.pth").is_file(),
            }
        )
    out.sort(key=lambda x: -x["mtime"])
    return out


def resolve_exp(name):
    if not name:
        exps = list_experiments()
        if not exps:
            raise HTTPException(status_code=404, detail="workdirs/ 下还没有实验")
        return exps[0]["name"]
    if "/" in name or "\\" in name or name in (".", ".."):
        raise HTTPException(status_code=400, detail="非法实验名")
    d = (WORKDIRS / name).resolve()
    if d.parent != WORKDIRS.resolve() or not d.is_dir():
        raise HTTPException(status_code=404, detail=f"实验不存在: {name}")
    return name


# ------------------------------------------------------------------ 读指标
def _parse_jsonl(path):
    records = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return records
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # 训练正在写的半行：丢弃
    return records


def read_metrics(exp):
    path = WORKDIRS / exp / "metrics.jsonl"
    if not path.is_file():
        return []
    st = path.stat()
    key = str(path)
    cached = _metrics_cache.get(key)
    if cached is None or cached["size"] != st.st_size:
        records = _parse_jsonl(path)
        _metrics_cache[key] = {"size": st.st_size, "records": records}
        return records
    return cached["records"]


def read_log(exp, offset=0, max_bytes=256 * 1024, max_lines=400):
    """按字节偏移读增量日志；只返回完整行（半行留到下次）。"""
    path = WORKDIRS / exp / "train.log"
    if not path.is_file():
        return {"lines": [], "offset": 0}
    size = path.stat().st_size
    if offset > size:
        offset = 0
    if offset >= size:
        return {"lines": [], "offset": size}

    with path.open("rb") as f:
        f.seek(offset)
        data = f.read(min(max_bytes, size - offset))

    cut = data.rfind(b"\n")
    if cut < 0:
        return {"lines": [], "offset": offset}

    chunk = data[: cut + 1]
    new_offset = offset + len(chunk)
    lines = chunk.decode("utf-8", errors="ignore").splitlines()
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    return {"lines": lines, "offset": new_offset}


# ------------------------------------------------------------------ 读系统
def _gpu_snapshot():
    global _gpu_ready
    if _gpu_ready is False:
        return None
    try:
        import pynvml
    except ImportError:
        _gpu_ready = False
        return None

    if _gpu_ready is None:
        try:
            pynvml.nvmlInit()
        except Exception:  # noqa: BLE001 - 无驱动/无 GPU 时永久关闭可选面板
            _gpu_ready = False
            return None
        _gpu_ready = True

    try:
        devices = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                devices.append(
                    {
                        "index": i,
                        "name": pynvml.nvmlDeviceGetName(h),
                        "util": util.gpu,
                        "mem_used_mb": round(mem.used / 1e6),
                        "mem_total_mb": round(mem.total / 1e6),
                        "temp_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                    }
                )
            except Exception:  # noqa: BLE001 - 单卡查询失败不影响其他卡
                continue
        return devices or None
    except Exception:  # noqa: BLE001 - 本轮采样失败，下轮继续尝试
        return None


def system_cpu_percent(min_interval=0.8):
    """自行按 cpu_times 差值算占用率：psutil.cpu_percent(None) 依赖调用间隔，
    而 SSE 每 1.5s 调一次会让它退化成 0.0，这里把采样间隔控制在 ≥0.8s 并缓存。"""
    now = time.time()
    if _cpu_cache["sample"] is not None and now - _cpu_cache["ts"] < min_interval:
        return _cpu_cache["value"]

    t = psutil.cpu_times()
    idle = float(t.idle) + float(getattr(t, "iowait", 0.0) or 0.0)
    total = float(sum(t))
    prev = _cpu_cache["sample"]
    _cpu_cache["sample"] = (idle, total)
    _cpu_cache["ts"] = now

    if prev is not None:
        di, dt = idle - prev[0], total - prev[1]
        if dt > 0:
            _cpu_cache["value"] = round(max(0.0, min(100.0, 100.0 * (1.0 - di / dt))), 1)
    return _cpu_cache["value"]


def process_snapshot(pid):
    """缓存 Process 对象：cpu_percent 首次调用恒为 0，必须复用同一实例才有值。"""
    if not pid or not psutil.pid_exists(pid):
        _proc_cache.pop(pid, None)
        return None

    p = _proc_cache.get(pid)
    if p is None:
        try:
            p = psutil.Process(pid)
            p.cpu_percent(None)  # 预热
            _proc_cache[pid] = p
        except psutil.Error:
            return None

    try:
        return {
            "rss_mb": round(p.memory_info().rss / 1e6, 1),
            "cpu_percent": round(p.cpu_percent(None), 1),
            "threads": p.num_threads(),
            "uptime_sec": round(time.time() - p.create_time(), 0),
        }
    except psutil.Error:
        _proc_cache.pop(pid, None)
        return None


def system_snapshot(pid=None):
    vm = psutil.virtual_memory()
    du = psutil.disk_usage(str(PROJECT_ROOT))

    return {
        "cpu_percent": system_cpu_percent(),
        "cpu_count": psutil.cpu_count(),
        "mem_total_gb": round(vm.total / 1e9, 1),
        "mem_used_gb": round(vm.used / 1e9, 1),
        "mem_percent": round(vm.percent, 1),
        "disk_free_gb": round(du.free / 1e9, 1),
        "disk_percent": round(du.percent, 1),
        "proc": process_snapshot(pid),
        "gpu": _gpu_snapshot(),
        "ts": round(time.time(), 2),
    }


# ------------------------------------------------------------------ 状态判定
def _heartbeat_age(exp, records):
    stamps = []
    if records:
        stamps.append(float(records[-1].get("ts", 0)))
    for name in ("metrics.jsonl", "train.log", "last_ckpt.pth"):
        p = WORKDIRS / exp / name
        if p.is_file():
            stamps.append(p.stat().st_mtime)
    if not stamps:
        return None
    return round(max(0.0, time.time() - max(stamps)), 1)


def _read_pid(exp):
    p = WORKDIRS / exp / "run.pid"
    if not p.is_file():
        return None
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None


def build_status(exp):
    records = read_metrics(exp)
    # 续训会写多条 meta：以最后一次为准（否则 ETA/总步数会用旧配置的）
    meta = next((r for r in reversed(records) if r.get("type") == "meta"), {})
    states = [r for r in records if r.get("type") == "state"]
    iters = [r for r in records if r.get("type") == "iter"]
    epochs = [r for r in records if r.get("type") == "epoch"]
    evals = [r for r in records if r.get("type") == "eval"]

    last_state = states[-1] if states else {}
    state = last_state.get("state", "unknown")

    pid = _read_pid(exp)
    alive = bool(pid and psutil.pid_exists(pid))
    if state == "running" and pid and not alive:
        state = "dead"

    hb = _heartbeat_age(exp, records)
    last_iter = iters[-1] if iters else {}
    last_epoch = epochs[-1] if epochs else {}
    last_eval = evals[-1] if evals else {}

    # ETA：最近 30 个 iter 记录的平均迭代速度
    total_iters = int(last_iter.get("total_iters") or meta.get("total_iters") or 0)
    if meta.get("max_iters"):  # 冒烟运行（--max-iters）时按截断后的总步数算进度
        total_iters = min(total_iters, int(meta["max_iters"]))

    eta_sec = None
    if state == "running" and len(iters) >= 2:
        tail = iters[-30:]
        dg = tail[-1].get("global_iter", 0) - tail[0].get("global_iter", 0)
        dt = tail[-1].get("ts", 0) - tail[0].get("ts", 0)
        if dg > 0 and dt > 0 and total_iters:
            remain = max(0, total_iters - int(last_iter.get("global_iter", 0)))
            eta_sec = round(remain * dt / dg)

    phase = "unknown"
    iters_per_epoch = int(meta.get("iters_per_epoch") or 0)
    warmup_iters = float(meta.get("warmup_epochs") or 0) * iters_per_epoch
    gi = int(last_iter.get("global_iter") or 0)
    if meta:
        if warmup_iters and gi < warmup_iters:
            phase = "warmup"
        elif gi >= int(meta.get("total_iters") or 0) - int(meta.get("no_aug_epochs") or 0) * iters_per_epoch:
            phase = "no_aug"
        else:
            phase = "cosine"

    anomalies = []
    print_interval = int(meta.get("print_interval") or 10)
    stall_limit = max(120, print_interval * 4)
    if state == "running" and hb is not None and hb > stall_limit:
        anomalies.append({"level": "error", "msg": f"{hb:.0f}s 没有新的指标/日志（阈值 {stall_limit}s），疑似卡住"})
    if state == "dead":
        anomalies.append({"level": "error", "msg": f"记录为 running 但进程 {pid} 已不存在（可能被强杀）"})
    if state == "failed":
        anomalies.append({"level": "error", "msg": "训练异常退出，见最近 traceback"})

    loss = last_iter.get("loss") or {}
    total_loss = loss.get("total")
    if total_loss is not None:
        try:
            if not (float(total_loss) == float(total_loss)) or float(total_loss) in (float("inf"), float("-inf")):
                anomalies.append({"level": "error", "msg": "loss 出现 NaN/Inf，训练已失效"})
        except (TypeError, ValueError):
            pass

    recent = [r["loss"]["total"] for r in iters[-50:] if (r.get("loss") or {}).get("total") is not None]
    if len(recent) >= 10 and total_loss is not None:
        srt = sorted(float(v) for v in recent)
        median = srt[len(srt) // 2]
        if median > 0 and float(total_loss) > 3 * median:
            anomalies.append({"level": "warn", "msg": f"loss {float(total_loss):.2f} 超过近 50 条中位数 {median:.2f} 的 3 倍"})

    if len(evals) >= 3:
        last3 = [e.get("mAP50_95") or 0.0 for e in evals[-3:]]
        if last3[0] >= last3[1] >= last3[2]:
            anomalies.append({"level": "warn", "msg": f"mAP 连续 3 次未提升（{last3[0]:.4f} → {last3[2]:.4f}），可考虑降 lr 或看是否过拟合"})

    return {
        "exp": exp,
        "state": state,
        "pid": pid,
        "alive": alive,
        "heartbeat_age": hb,
        "report_file": REPORT_NAME if (WORKDIRS / exp / REPORT_NAME).is_file() else None,
        "report_path": str(WORKDIRS / exp / REPORT_NAME),
        "epoch": last_iter.get("epoch") or last_epoch.get("epoch") or 0,
        "total_epochs": meta.get("epochs") or last_iter.get("total_epochs") or 0,
        "it_in_epoch": last_iter.get("it_in_epoch"),
        "iters_per_epoch": iters_per_epoch or last_iter.get("iters_per_epoch"),
        "global_iter": gi,
        "total_iters": total_iters,
        "lr": last_iter.get("lr") or last_epoch.get("lr"),
        "phase": phase,
        "eta_sec": eta_sec,
        "speed": last_iter.get("img_per_s"),
        "loss": loss,
        "num_fg": last_iter.get("num_fg"),
        "epoch_avg_loss": last_epoch.get("avg_loss"),
        "best": {"mAP50": last_eval.get("mAP50"), "mAP50_95": last_eval.get("mAP50_95"), "epoch": last_eval.get("epoch")},
        "anomaly": anomalies,
        "meta": {k: v for k, v in meta.items() if k not in ("seq", "ts", "type")},
        "system": system_snapshot(pid),
        "counts": {"iters": len(iters), "epochs": len(epochs), "evals": len(evals)},
        "now": round(time.time(), 2),
    }


# --------------------------------------------------------------------- 路由
@app.get("/", response_class=HTMLResponse)
def index(token: str = Query(default="")):
    _check_token(token)
    if not WEB_PAGE.is_file():
        return HTMLResponse("<h3>缺少 web/dashboard.html</h3>", status_code=500)
    return HTMLResponse(WEB_PAGE.read_text(encoding="utf-8"))


@app.get("/api/experiments")
def api_experiments(token: str = ""):
    _check_token(token)
    return {"experiments": list_experiments()}


@app.get("/api/status")
def api_status(exp: str = "", token: str = ""):
    _check_token(token)
    return build_status(resolve_exp(exp))


@app.get("/api/metrics")
def api_metrics(exp: str = "", since: int = 0, limit: int = 6000, token: str = ""):
    _check_token(token)
    name = resolve_exp(exp)
    records = [r for r in read_metrics(name) if r.get("seq", 0) > since]
    return {"exp": name, "records": records[-limit:], "count": len(records)}


@app.get("/api/logs")
def api_logs(exp: str = "", offset: int = 0, token: str = ""):
    _check_token(token)
    name = resolve_exp(exp)
    out = read_log(name, offset)
    return {"exp": name, **out}


@app.get("/api/stream")
async def api_stream(exp: str = "", since: int = 0, offset: int = 0, token: str = ""):
    _check_token(token)
    name = resolve_exp(exp)
    interval = float(STATE["interval"])

    async def gen():
        last_seq = int(since)
        log_offset = int(offset)
        try:
            while True:
                status = build_status(name)
                records = [r for r in read_metrics(name) if r.get("seq", 0) > last_seq]
                if records:
                    last_seq = max(r.get("seq", 0) for r in records)
                log_part = read_log(name, log_offset)
                log_offset = log_part["offset"]

                payload = {"status": status, "metrics": records, "logs": log_part["lines"], "log_offset": log_offset}
                yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/health")
def api_health():
    return {"ok": True, "experiments": len(list_experiments()), "now": time.time()}


# --------------------------------------------------------------------- 启动
def ensure_report(exp):
    """确保静态看板存在（训练结束时 Trainer 已生成；这里兜底老实验或生成失败的情况）。"""
    target = WORKDIRS / exp / REPORT_NAME
    if target.is_file():
        return target
    try:
        return build_static_report(WORKDIRS / exp)
    except Exception as e:  # noqa: BLE001
        print(f"[看板] 静态报告生成失败: {type(e).__name__}: {e}")
        return None


def watch_finish(server, exp, exit_after):
    """只在本进程**亲眼看到** running→结束 时才退出，避免一打开历史实验就秒退。"""
    seen_running = False
    done_at = None
    while not server.should_exit:
        time.sleep(3)
        try:
            st = build_status(exp)
        except Exception:  # noqa: BLE001
            continue

        if st["state"] == "running":
            seen_running = True
            done_at = None
            continue

        if seen_running and st["state"] in ("finished", "failed", "killed", "dead"):
            if done_at is None:
                done_at = time.time()
                p = ensure_report(exp)
                print(f"\n[看板] 训练已结束（{st['state']}），静态报告: {p}")
                print(f"[看板] {exit_after:.0f}s 后关闭实时服务；要继续看历史请加 --keep-alive")
            if time.time() - done_at >= exit_after:
                print("[看板] 实时服务退出（静态报告不受影响）")
                server.should_exit = True
                return


def main():
    ap = argparse.ArgumentParser(
        description="训练实时看板（只读）；训练结束后自动生成单文件报告并关闭实时服务"
    )
    ap.add_argument("--exp", default="", help="实验名（默认自动选 workdirs/ 下最新的）")
    ap.add_argument("--host", default="0.0.0.0", help="监听地址（局域网看用 0.0.0.0，仅本机用 127.0.0.1）")
    ap.add_argument("--port", type=int, default=8080, help="端口，默认 8080")
    ap.add_argument("--token", default="", help="可选访问口令（局域网建议设置）")
    ap.add_argument("--interval", type=float, default=1.5, help="SSE 推送间隔秒，默认 1.5")
    ap.add_argument("--keep-alive", action="store_true", help="训练结束后不退出实时服务（默认退出）")
    ap.add_argument("--exit-after", type=float, default=45, help="训练结束后保留实时服务的秒数，默认 45")
    ap.add_argument("--quiet", action="store_true", help="不打印启动横幅（由训练入口打印地址时用）")
    args = ap.parse_args()

    STATE["token"] = args.token.strip()
    STATE["interval"] = max(0.5, float(args.interval))

    exp = ""
    if not WORKDIRS.is_dir() or not list_experiments():
        print(f"[warn] {WORKDIRS} 下还没有实验产物，页面会显示「无数据」。先跑一次 scripts/train.py")
    else:
        exp = resolve_exp(args.exp)
        STATE["exp"] = exp

    psutil.cpu_percent(None)  # 预热，避免首帧 0%
    system_cpu_percent(min_interval=0)
    _gpu_snapshot()

    if not args.quiet:
        print("=" * 66)
        print("YOLOX 训练看板（只读）" + (f" · {exp}" if exp else ""))
        print(f"  本机  : http://127.0.0.1:{args.port}/" + (f"?token={STATE['token']}" if STATE["token"] else ""))
        for ip in lan_ips():
            print(f"  局域网: http://{ip}:{args.port}/" + (f"?token={STATE['token']}" if STATE["token"] else ""))
        if not STATE["token"]:
            print("  [提示] 未设 --token：同网段任何人都能打开，仅建议在内网临时使用")
        if not args.keep_alive:
            print(f"  训练结束后 {args.exit_after:.0f}s 自动关闭，并生成 workdirs/<exp>/{REPORT_NAME}")
        print("=" * 66)

    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning"))
    STATE["server"] = server
    if exp and not args.keep_alive:
        threading.Thread(target=watch_finish, args=(server, exp, args.exit_after), daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
