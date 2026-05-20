#!/usr/bin/env python3
"""algo/classification.py — 图像分类 (P1-5).

支持:
    - Ultralytics YOLO11-cls (推荐, 5 size)
    - MobileNetV3 / ResNet18 ONNX backbone (后续 P2 补)

输出: ClassificationResult(top1_id, top1_label, top1_conf, topk: list[(id, label, conf)])
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .base import AlgoBase

logger = logging.getLogger("auto_vision.algo.classification")


@dataclass
class ClassificationResult:
    top1_id: int
    top1_label: str
    top1_conf: float
    topk: List[Tuple[int, str, float]] = field(default_factory=list)
    raw_probs: Optional[np.ndarray] = None


class Classifier(AlgoBase):
    """YOLO11-cls 统一入口"""

    PLATFORM_CAPABILITY = {
        "k230":     {"max_imgsz": 224, "models": ["yolo11n-cls", "mobilenetv3_small"], "format": "kmodel"},
        "maixcam":  {"max_imgsz": 224, "models": ["yolo11n-cls", "mobilenetv3_small"], "format": "cvimodel"},
        "maixcam2": {"max_imgsz": 224, "models": ["yolo11n-cls", "yolo11s-cls", "mobilenetv3_large"], "format": "axmodel"},
        "rk3588":   {"max_imgsz": 224, "models": ["yolo11s-cls", "yolo11m-cls", "resnet50"], "format": "rknn"},
        "jetson_orin_nano_super": {"max_imgsz": 384, "models": ["*"], "format": "engine"},
        "pc":       {"max_imgsz": 1024, "models": ["*"], "format": "pt|onnx"},
    }

    def __init__(self, platform: str = "pc", config: Optional[dict] = None,
                 model_path: Optional[str] = None,
                 labels: Optional[List[str]] = None):
        cfg = config or {}
        if model_path:
            cfg["model_path"] = model_path
        super().__init__(platform, cfg)
        self.labels = labels or [f"class_{i}" for i in range(1000)]  # ImageNet 默认 1000
        self._model = None
        self._backend = None
        self._load()

    def _load(self):
        path = self.config.get("model_path")
        if not path:
            logger.warning("No model_path; predict() returns dummy")
            return
        if self.platform in ("jetson_orin_nano_super", "pc"):
            try:
                from ultralytics import YOLO
                self._model = YOLO(path)
                self._backend = "ultralytics"
                # ultralytics 模型自带 names
                if hasattr(self._model, "names") and self._model.names:
                    self.labels = [self._model.names[i] for i in sorted(self._model.names)]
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

    def predict(self, frame: np.ndarray, top_k: int = 5, **kwargs) -> ClassificationResult:
        if self._backend == "ultralytics":
            return self._predict_ultralytics(frame, top_k)
        elif self._backend == "rknnlite":
            return self._predict_rknn(frame, top_k)
        return self._dummy()

    def _predict_ultralytics(self, frame, top_k):
        results = self._model.predict(frame,
                                       imgsz=self.config.get("imgsz", 224),
                                       verbose=False)
        r = results[0]
        if r.probs is None:
            return self._dummy()
        probs = r.probs.data.cpu().numpy()
        top_indices = probs.argsort()[::-1][:top_k]
        topk = [(int(i), self.labels[i] if i < len(self.labels) else str(i), float(probs[i]))
                for i in top_indices]
        return ClassificationResult(
            top1_id=int(top_indices[0]),
            top1_label=self.labels[top_indices[0]] if top_indices[0] < len(self.labels) else str(top_indices[0]),
            top1_conf=float(probs[top_indices[0]]),
            topk=topk, raw_probs=probs,
        )

    def _predict_rknn(self, frame, top_k):
        """RKNN 分类推理 (cls 后无 sigmoid/softmax，需手动)"""
        import cv2
        imgsz = self.config.get("imgsz", 224)
        img = cv2.resize(frame, (imgsz, imgsz))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        outputs = self._model.inference(inputs=[img_rgb])
        if not outputs:
            return self._dummy()
        logits = np.asarray(outputs[0]).flatten()
        # softmax
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        idx = probs.argsort()[::-1][:top_k]
        topk = [(int(i), self.labels[i] if i < len(self.labels) else str(i), float(probs[i]))
                for i in idx]
        return ClassificationResult(
            top1_id=int(idx[0]),
            top1_label=self.labels[idx[0]] if idx[0] < len(self.labels) else str(idx[0]),
            top1_conf=float(probs[idx[0]]), topk=topk, raw_probs=probs,
        )

    def _dummy(self) -> ClassificationResult:
        return ClassificationResult(top1_id=-1, top1_label="unknown", top1_conf=0.0)
