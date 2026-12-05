"""YOLOX-s 通用目标检测工程（自建工程层 + 官方核心移植，见开发文档 §1.5 方案 C）。"""

__version__ = "0.1.0"

from .core import get_model  # noqa: F401

__all__ = ["get_model", "__version__"]
