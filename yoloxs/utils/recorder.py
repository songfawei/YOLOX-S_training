"""训练指标落盘（JSONL），供实时看板只读消费。

设计口径：
- **只追加写**：每行一条 JSON，训练进程写、看板进程读，不做任何进程间通信；
- 单行原子写 + flush：看板 tail 时最多看到"半行"，读侧丢弃即可（服务端已处理）；
- `seq` 跨进程重启连续：启动时从文件尾部恢复，续训不会让前端序号错乱；
- 训练侧开销：每条记录一次 `json.dumps` + 一次 `write+flush`，每 10 iter 一次，可忽略。

记录类型（`type`）：
    meta  运行元信息（写一次）
    iter  每 print_interval 一条：loss 分量、lr、num_fg、速度
    epoch 每轮结束：avg loss、耗时
    eval  每次验证：mAP50 / mAP50-95 / P / R / best
    state running / finished / failed / killed（含 traceback 摘要）
"""

import json
import os
import time
from collections import deque
from pathlib import Path

__all__ = ["TrainRecorder", "RECORD_TYPES"]

RECORD_TYPES = ("meta", "iter", "epoch", "eval", "state")


class TrainRecorder:
    def __init__(self, workdir, exp_name=None, meta=None):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.path = self.workdir / "metrics.jsonl"
        self.exp_name = exp_name or self.workdir.name

        self._seq = self._recover_seq()
        self._fh = self.path.open("a", encoding="utf-8")
        self._recent = deque(maxlen=20)  # (ts, global_iter)
        self._batch_size = int((meta or {}).get("batch_size", 1))

        pid_file = self.workdir / "run.pid"
        pid_file.write_text(str(os.getpid()), encoding="utf-8")

        self._write(
            "meta",
            exp_name=self.exp_name,
            pid=os.getpid(),
            started_at=time.time(),
            **(meta or {}),
        )

    # ------------------------------------------------------------------ 底层
    def _recover_seq(self):
        """从文件末尾恢复 seq，保证续训后序号单调递增。"""
        if not self.path.is_file() or self.path.stat().st_size == 0:
            return 0
        with self.path.open("rb") as f:
            f.seek(max(0, self.path.stat().st_size - 8192))
            tail = f.read().decode("utf-8", errors="ignore")
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                return int(json.loads(line).get("seq", 0))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        return 0

    def _write(self, rtype, **fields):
        self._seq += 1
        rec = {"seq": self._seq, "ts": round(time.time(), 3), "type": rtype}
        rec.update(fields)
        self._fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._fh.flush()
        return rec

    # ------------------------------------------------------------------ 记录
    def iter(self, epoch, total_epochs, it_in_epoch, iters_per_epoch, global_iter, total_iters, lr, losses, num_fg,
             grad_norm=None):
        now = time.time()
        self._recent.append((now, global_iter))
        speed = None
        if len(self._recent) >= 2:
            t0, g0 = self._recent[0]
            dt = now - t0
            if dt > 0:
                speed = round((global_iter - g0) / dt * self._batch_size, 2)

        return self._write(
            "iter",
            epoch=epoch,
            total_epochs=total_epochs,
            it_in_epoch=it_in_epoch,
            iters_per_epoch=iters_per_epoch,
            global_iter=global_iter,
            total_iters=total_iters,
            lr=lr,
            loss={k: round(float(v), 4) for k, v in losses.items()},
            num_fg=int(num_fg),
            grad_norm=None if grad_norm is None else round(float(grad_norm), 4),
            img_per_s=speed,
        )

    def epoch(self, epoch, total_epochs, avg_loss, duration_sec, lr, grad_norm_avg=None):
        return self._write(
            "epoch",
            epoch=epoch,
            total_epochs=total_epochs,
            avg_loss=round(float(avg_loss), 4),
            duration_sec=round(float(duration_sec), 1),
            lr=lr,
            grad_norm_avg=None if grad_norm_avg is None else round(float(grad_norm_avg), 4),
        )

    def eval(self, epoch, report, best_map=None, is_best=False, val_loss=None):
        return self._write(
            "eval",
            epoch=epoch,
            mAP50=report.get("mAP50"),
            mAP50_95=report.get("mAP50_95"),
            precision=report.get("precision"),
            recall=report.get("recall"),
            f1=report.get("f1"),
            val_loss=val_loss,
            per_class=report.get("per_class"),
            zero_gt_classes=report.get("zero_gt_classes"),
            best_map=best_map,
            is_best=bool(is_best),
            seconds=report.get("seconds"),
        )

    def state(self, state, **extra):
        return self._write("state", state=state, **extra)

    def close(self):
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001 - 关闭失败不该影响训练收尾
            pass
