"""推理（开发文档 §4.5 / §4.6.4）。

- 逐图动态尺寸：`scale = min(sqrt(P/(w0*h0)), max_side/max(w0,h0), upscale_limit)`；
- letterbox 后记录 `scale` / `pad`，出框后按 `x_ori = (x_net - dw)/scale` 还原；
- 支持 PyTorch ckpt 与 ONNX 两种后端（`--ckpt xxx.onnx` 自动切换）。
"""

from pathlib import Path

import numpy as np
import torch

from ..core import get_model, resolve_device
from ..data.sizing import SizePlanner
from ..utils.boxes import decode_outputs, postprocess
from ..utils.checkpoint import load_checkpoint
from ..utils.image import imread_unicode, letterbox, restore_boxes

__all__ = ["Predictor"]


class Predictor:
    def __init__(self, cfg, ckpt=None, device=None):
        self.cfg = cfg
        self.device = resolve_device(device or cfg.get("device", "auto"))
        self.planner = SizePlanner(cfg)
        self.num_classes = len(cfg["data"]["class_names"])
        self.class_names = list(cfg["data"]["class_names"])

        test = cfg.get("test", {})
        self.conf_thre = float(test.get("conf_thre", 0.25))
        self.nms_thre = float(test.get("nms_thre", 0.45))
        self.strides = tuple((cfg.get("model") or {}).get("strides", (8, 16, 32)))

        self.model = None
        self.ort = None
        self.ort_input = None

        if ckpt is None:
            raise ValueError("Predictor 需要 ckpt（PyTorch .pth 或 .onnx）")

        # 最近一次前向的输入尺寸与还原参数（供日志核对 §9.9）
        self.last_net_hw = None
        self.last_scale = None
        self.last_pad = None
        self.last_ori_hw = None

        ckpt_path = Path(ckpt)
        if ckpt_path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            self.ort = ort.InferenceSession(str(ckpt_path), providers=["CPUExecutionProvider"])
            self.ort_input = self.ort.get_inputs()[0].name
        else:
            model = get_model(cfg, num_classes=self.num_classes, device=str(self.device))
            state = load_checkpoint(ckpt_path, map_location=str(self.device))
            # 推理应使用 EMA 权重：model_for_infer 是它的别名（新 ckpt），旧 ckpt 退回 ema / model
            sd = state.get("model_for_infer") or state.get("ema") or state.get("model")
            if sd is None:
                raise KeyError(f"{ckpt_path} 中既没有 model_for_infer / ema，也没有 model 权重")
            model.load_state_dict(sd)
            model.eval()
            self.model = model

    # ------------------------------------------------------------------ 预处理
    def preprocess(self, img):
        h0, w0 = img.shape[:2]
        w, h = self.planner.plan_single(w0, h0)
        net_hw = (h, w)

        lb, scale, pad = letterbox(img, net_hw)
        tensor = torch.from_numpy(np.ascontiguousarray(lb.transpose(2, 0, 1))).float()[None].to(self.device)
        return tensor, scale, pad, net_hw

    # ------------------------------------------------------------------ 前向
    def _forward(self, tensor, net_hw):
        if self.ort is not None:
            raw = self.ort.run(None, {self.ort_input: tensor.cpu().numpy()})[0]
            return torch.from_numpy(decode_outputs(raw, net_hw, self.strides))
        with torch.no_grad():
            return self.model(tensor)

    # ------------------------------------------------------------------ 推理
    def predict(self, img, conf_thre=None, nms_thre=None):
        """返回 (boxes_ori (N,4) xyxy 原图尺度, scores (N,), cls_ids (N,))。"""
        conf_thre = self.conf_thre if conf_thre is None else float(conf_thre)
        nms_thre = self.nms_thre if nms_thre is None else float(nms_thre)

        tensor, scale, pad, net_hw = self.preprocess(img)
        self.last_net_hw, self.last_scale, self.last_pad = net_hw, scale, pad
        self.last_ori_hw = img.shape[:2]
        out = self._forward(tensor, net_hw)
        dets = postprocess(out.float().cpu(), self.num_classes, conf_thre, nms_thre, False)[0]

        if dets is None or len(dets) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

        d = dets.numpy()
        boxes = restore_boxes(d[:, :4], scale, pad)
        h0, w0 = img.shape[:2]
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, w0 - 1)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h0 - 1)
        return boxes, d[:, 4].astype(np.float32), d[:, 6].astype(np.int64)

    def predict_path(self, path, **kwargs):
        img = imread_unicode(path)
        if img is None:
            raise FileNotFoundError(f"读图失败: {path}")
        return self.predict(img, **kwargs), img
