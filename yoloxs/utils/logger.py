"""控制台 + 文件双写日志（§3 utils/logger.py）。"""

import sys
import time
from pathlib import Path

__all__ = ["Logger"]


class Logger:
    def __init__(self, log_file=None, quiet=False):
        self.log_file = Path(log_file) if log_file else None
        self.quiet = quiet
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            # 每次训练新建（同一 exp 重跑时覆盖，避免日志混在一起）
            self.log_file.write_text("", encoding="utf-8")

    def _write(self, level, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {level} {msg}"
        if not self.quiet:
            print(line, flush=True)
        if self.log_file:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def info(self, msg):
        self._write("INFO ", msg)

    def warn(self, msg):
        self._write("WARN ", msg)

    def error(self, msg):
        self._write("ERROR", msg)
        print(msg, file=sys.stderr, flush=True)

    # 允许 logger("任意文本") 的简写
    def __call__(self, msg):
        self.info(msg)
