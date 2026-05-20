#!/usr/bin/env python3
"""algo/segmentation.py — 实例 / 语义分割 (P1-2).

复用 Ultralytics YOLO11-seg + DeepLabV3-MobileNet (经典语义) 兜底.
输出 sv.Detections.mask (N, H, W) bool.

参考: https://docs.ultralytics.com/tasks/segment/
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np

from .base import DetectorBase, make_detections, HAS_SUPERVISION

logger = logging.getLogger("auto_vision.algo.segmentation")


class Segmenter(DetectorBase):
    """YOLO-seg 统一入口（实例分割）"""

    PLATFORM_CAPABILITY = {
        "k230":     {"max_imgsz": 320, "models": ["yolo11n-seg"], "format": "kmodel"},
        "maixcam":  {"max_imgsz": 320, "models": ["yolo11n-seg"], "format": "cvimodel"},
        "maixcam2": {"max_imgsz": 640, "models": ["yolo11n-seg", "yolo11s-seg"], "format": "axmodel"},
        "rk3588":   {"max_imgsz": 640, "models": ["yolo11n-seg", "yolo11s-seg", "yolo11m-seg"], "format": "rknn"},
        "jetson_orin_nano_super": {"max_imgsz": 1280,
                                    "models": ["yolo11n-seg", "yolo11s-seg", "yolo11m-seg", "yolo11l-seg"],
                                    "format": "engine"},
        "pc":       {"max_imgsz": 1920, "models": ["*"], "format": "pt|onnx"},
    }

    def __init__(self, platform: str = "pc", config: Optional[dict] = None,
                 model_path: Optional[str] = None):
        cfg = config or {}
        if model_path:
            cfg["model_path"] = model_path
        super().__init__(platform, cfg)
        self._model = None
        self._backend = None
        self._load()

    def _load(self):
        path = self.config.get("model_path")
        if not path:
            logger.warning("No model_path")
            return
        if self.platform in ("jetson_orin_nano_super", "pc"):
            try:
                from ultralytics import YOLO
                self._model = YOLO(path)
                self._backend = "ultralytics"
            except ImportError:
                logger.error("pip install ultralytics"); raise
        elif self.platform == "rk3588":
            try:
                from rknnlite.api import RKNNLite
                self._model = RKNNLite()
                self._model.load_rknn(path)
                self._model.init_runtime()
                self._backend = "rknnlite"
            except ImportError:
                logger.warning("rknnlite 未装")
        else:
            logger.info(f"[{self.platform}] PC 端不能推理板端模型；用 adapter 生成模板")

    def predict(self, frame: np.ndarray, conf: float = 0.25, **kwargs):
        """返回 sv.Detections 含 mask"""
        if self._backend == "ultralytics":
            return self._predict_ultralytics(frame, conf)
        warnings.warn(f"backend not loaded for {self.platform}")
        return make_detections(xyxy=np.zeros((0, 4)))

    def _predict_ultralytics(self, frame, conf):
        results = self._model.predict(frame, conf=conf,
                                       imgsz=self.config.get("imgsz", 640),
                                       verbose=False)
        r = results[0]
        if HAS_SUPERVISION:
            import supervision as sv
            return sv.Detections.from_ultralytics(r)
        # fallback
        if r.boxes is None or len(r.boxes) == 0:
            return make_detections(xyxy=np.zeros((0, 4)))
        xyxy = r.boxes.xyxy.cpu().numpy()
        masks = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else None
        return make_detections(
            xyxy=xyxy,
            confidence=r.boxes.conf.cpu().numpy(),
            class_id=r.boxes.cls.cpu().numpy().astype(int),
            mask=masks,
        )


# ============ 辅助：mask 可视化 ============
def overlay_masks(image: np.ndarray, detections,
                   alpha: float = 0.5,
                   colors: Optional[list] = None) -> np.ndarray:
    """半透明叠加 mask 到原图"""
    if not hasattr(detections, "mask") or detections.mask is None:
        return image
    import cv2
    out = image.copy().astype(np.float32)
    if colors is None:
        # 自动调色板
        np.random.seed(42)
        colors = [(np.random.rand(3) * 255).tolist() for _ in range(len(detections.mask))]
    for m, color in zip(detections.mask, colors):
        if m.shape[:2] != image.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (image.shape[1], image.shape[0])).astype(bool)
        for c in range(3):
            out[..., c] = np.where(m, out[..., c] * (1 - alpha) + color[c] * alpha, out[..., c])
    return out.astype(np.uint8)
