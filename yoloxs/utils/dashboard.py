"""训练开始时自动拉起实时看板（独立只读子进程）。

设计：
- 看板仍然是 `scripts/serve_dashboard.py` 这个**独立进程**（崩溃/卡住都不影响训练）；
- 训练进程只负责：挑端口 → 拉起 → 等健康检查通过 → 在控制台打印地址；
- 8080 被别的程序占用时自动顺延；若占用者本身就是一个看板（`/api/health` 通），直接复用；
- 任何一步失败都只告警，**绝不让训练失败**；
- 看板进程自带「训练结束后 45s 自动关闭」（见 serve_dashboard.watch_finish）。
"""

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_SCRIPT = PROJECT_ROOT / "scripts" / "serve_dashboard.py"

DEFAULT_PORT = 8080
PORT_SCAN = 10  # 8080 起最多顺延 9 个端口

__all__ = ["start_dashboard", "lan_ips", "pick_port"]


# ------------------------------------------------------------------ 探测
def _bind_ok(port: int) -> bool:
    """端口能不能被本机绑定（0.0.0.0，能发现绑在任意网卡上的冲突）。

    注意：**不能设 SO_REUSEADDR** —— Windows 上它允许绑定已被占用的端口，
    会把"占用中"误判成"空闲"，随后 uvicorn 绑定失败（WinError 10048）。
    """
    s = socket.socket()
    try:
        s.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _health(port: int, timeout: float = 0.5) -> bool:
    """端口上是否已经跑着本项目的看板（/api/health 返回 ok）。"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=timeout) as r:
            return bool(json.loads(r.read().decode("utf-8")).get("ok"))
    except Exception:  # noqa: BLE001 - 连不上/不是 JSON 都当"没有看板"
        return False


def pick_port(preferred: int = DEFAULT_PORT):
    """返回 (port, reused)。reused=True 表示该端口上已有看板，直接复用。"""
    for port in range(int(preferred), int(preferred) + PORT_SCAN):
        if _health(port):
            return port, True
        if _bind_ok(port):
            return port, False
    return None, False


def lan_ips():
    """本机可用的私有 IPv4 地址（给局域网看板用）：跳过未启用网卡、回环与 169.254.* 兜底地址。"""
    ips = set()
    try:
        import psutil

        stats = psutil.net_if_stats()
        for name, addrs in psutil.net_if_addrs().items():
            st = stats.get(name)
            if st is not None and not st.isup:
                continue
            for a in addrs:
                if a.family != socket.AF_INET:
                    continue
                ip = a.address
                if ip.startswith(("127.", "0.", "169.254.")):
                    continue
                ips.add(ip)
    except Exception:  # noqa: BLE001 - 无 psutil / 取网卡失败都不该影响训练
        pass
    if not ips:
        try:
            ip = socket.gethostbyname(socket.gethostname())
            if not ip.startswith(("127.", "169.254.")):
                ips.add(ip)
        except OSError:
            pass
    # 192.168 / 10. 这类常见内网排前面，虚拟网卡（172.16-31）排后面
    def rank(ip):
        return (not ip.startswith(("192.168.", "10.")), ip)

    return sorted(ips, key=rank)


# ------------------------------------------------------------------ 输出
def _info(logger, msg):
    if logger is not None:
        logger.info(msg)
    else:
        print(msg, flush=True)


def _warn(logger, msg):
    if logger is not None:
        logger.warn(msg)
    else:
        print(msg, flush=True)


def _tail(path: Path, n: int = 8) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = "\n".join("    " + ln for ln in lines[-n:])
    return f"\n  最近日志:\n{tail}" if tail else ""


# ------------------------------------------------------------------ 启动
def start_dashboard(exp, logger=None, enabled=True, port=DEFAULT_PORT, wait=10.0):
    """训练期间确保有一个实时看板在跑，并把地址打到控制台。

    Returns:
        dict(port, urls, reused, proc) 或 None（未启动/启动失败，训练继续）
    """
    if not enabled:
        return None
    if not SERVER_SCRIPT.is_file():
        _warn(logger, f"[看板] 找不到 {SERVER_SCRIPT}，跳过自动启动")
        return None

    chosen, reused = pick_port(port)
    if chosen is None:
        _warn(
            logger,
            f"[看板] {port}–{int(port) + PORT_SCAN - 1} 端口都被占用，实时看板未启动；"
            f"可换端口：--dashboard-port 8099",
        )
        return None

    urls = [f"http://127.0.0.1:{chosen}/?exp={exp}"]
    urls += [f"http://{ip}:{chosen}/?exp={exp}" for ip in lan_ips()]

    if reused:
        _info(logger, f"[看板] 检测到已有实时看板在 :{chosen}，直接复用（不重复启动）")
        _info(logger, f"[看板] 本机地址: {urls[0]}")
        return {"port": chosen, "urls": urls, "reused": True, "proc": None}

    workdir = PROJECT_ROOT / "workdirs" / str(exp)
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "dashboard.log"

    cmd = [sys.executable, str(SERVER_SCRIPT), "--exp", str(exp), "--port", str(chosen), "--quiet"]
    # 独立进程组：训练终端里按 Ctrl+C 只打断训练，看板仍能把 killed 状态显示完再自动关闭
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    try:
        with log_path.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} 启动看板 :{chosen} ====\n")
            fh.flush()
            # 子进程自己持有 dup 出来的句柄，父进程关掉不影响它
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
            )
    except Exception as e:  # noqa: BLE001
        _warn(logger, f"[看板] 拉起失败（{type(e).__name__}: {e}），训练继续；可手动跑 scripts/serve_dashboard.py")
        return None

    # 等健康检查通过：uvicorn 起得很快，通常 1s 内
    deadline = time.time() + float(wait)
    ok = False
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        if _health(chosen):
            ok = True
            break
        time.sleep(0.25)

    if not ok:
        code = proc.poll()
        tail = _tail(log_path)
        hint = "端口被占用" if ("10048" in tail or "address already" in tail.lower()) else "没装 fastapi/uvicorn/psutil"
        _warn(
            logger,
            f"[看板] 启动失败（进程退出码 {code}）。日志: {log_path}{tail}\n"
            f"  排查：{hint}；可换端口 --dashboard-port 8099，或 pip install -r requirements.txt",
        )
        if code is None:
            proc.terminate()
        return None

    _info(logger, "[看板] 实时看板已启动（训练结束后 45s 自动关闭）")
    _info(logger, f"[看板] 本机  : {urls[0]}")
    for u in urls[1:3]:
        _info(logger, f"[看板] 局域网: {u}")
    if len(urls) > 3:
        _info(logger, f"[看板] 另有 {len(urls) - 3} 个网卡地址未列出（多网卡/虚拟网卡）")
    _info(logger, "[看板] 不想开看板：训练时加 --no-dashboard（或配置 train.dashboard: false）")
    return {"port": chosen, "urls": urls, "reused": False, "proc": proc}
