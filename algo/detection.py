#!/usr/bin/env python3
"""algo/detection.py — 检测器统一插件.

平台后端分发：
    Jetson      → ultralytics YOLO(.engine)
    RK3588      → rknnlite (lazy import)
    MaixCAM/Pro/2 → 不在 PC 侧推理，仅生成模板（用 adapters/maix_*.py）
    K230        → 同上

PC 调试模式：可直接用 ultralytics ONNX/PT inference，不依赖板端 backend.

输出统一 sv.Detections。
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from .base import DetectorBase, make_detections, HAS_SUPERVISION

logger = logging.getLogger("auto_vision.algo.detection")


class Detector(DetectorBase):
    """YOLO 检测器统一入口"""

    # codex 红线：每平台 capability，超出则降档
    PLATFORM_CAPABILITY = {
        "k230":     {"max_imgsz": 320, "models": ["yolo11n", "yolov8n", "yolov5n"], "format": "kmodel"},
        "maixcam":  {"max_imgsz": 320, "models": ["yolo11n", "yolov8n", "yolov5n"], "format": "cvimodel"},
        "maixcam2": {"max_imgsz": 640, "models": ["yolo11n", "yolo11s", "yolov8n", "yolov8s"], "format": "axmodel"},
        "rk3588":   {"max_imgsz": 640, "models": ["yolo11n", "yolo11s", "yolo11m", "yolov8n", "yolov8s"], "format": "rknn"},
        "jetson_orin_nano_super": {"max_imgsz": 1280, "models": ["yolo11n", "yolo11s", "yolo11m", "yolo11l"], "format": "engine"},
        # PC 调试模式（默认）
        "pc":       {"max_imgsz": 1920, "models": ["*"], "format": "pt|onnx"},
    }

    def __init__(self, platform: str = "pc", config: Optional[dict] = None,
                 model_path: Optional[str] = None):
        cfg = config or {}
        if model_path:
            cfg["model_path"] = model_path
        super().__init__(platform, cfg)
        self._backend = None
        self._model = None
        self._load_backend()

    def _load_backend(self):
        """根据 platform 加载对应推理后端"""
        model_path = self.config.get("model_path")
        if not model_path:
            logger.warning("No model_path; predict() will fail until set")
            return

        if self.platform == "rk3588":
            try:
                from rknnlite.api import RKNNLite
                self._model = RKNNLite()
                assert self._model.load_rknn(model_path) == 0
                core_mask = self.config.get("npu_core_mask", "NPU_CORE_0_1_2")
                core = getattr(RKNNLite, core_mask, RKNNLite.NPU_CORE_AUTO)
                self._model.init_runtime(core_mask=core)
                self._backend = "rknnlite"
            except ImportError:
                logger.warning("rknnlite 未装；PC 上无法推理 RK3588 模型")
                self._backend = None
        elif self.platform in ("jetson_orin_nano_super", "pc"):
            try:
                from ultralytics import YOLO
                self._model = YOLO(model_path)
                self._backend = "ultralytics"
            except ImportError:
                logger.error("pip install ultralytics")
                raise
        else:
            # K230 / MaixCAM 系列：PC 侧无法推理板端模型
            logger.info(f"[{self.platform}] PC 侧不能推理，仅生成模板。用 adapters/{self.platform}*.py")
            self._backend = "template_only"

    def predict(self, frame: np.ndarray, conf: float = 0.25, iou: float = 0.45):
        """输入 BGR ndarray，返回 sv.Detections 或 DetectionsCompat"""
        if self._backend == "ultralytics":
            return self._predict_ultralytics(frame, conf, iou)
        elif self._backend == "rknnlite":
            return self._predict_rknn(frame, conf, iou)
        else:
            warnings.warn(f"backend not loaded for {self.platform}, returning empty")
            return make_detections(xyxy=np.zeros((0, 4)))

    def _predict_ultralytics(self, frame, conf, iou):
        results = self._model.predict(frame, conf=conf, iou=iou,
                                       imgsz=self.config.get("imgsz", 640),
                                       verbose=False)
        r = results[0]
        if HAS_SUPERVISION:
            import supervision as sv
            return sv.Detections.from_ultralytics(r)
        else:
            xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            return make_detections(
                xyxy=xyxy,
                confidence=r.boxes.conf.cpu().numpy() if r.boxes is not None else None,
                class_id=r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else None,
            )

    def _predict_rknn(self, frame, conf, iou):
        """RKNN 推理 + YOLO11 解码（用 templates/rk3588_yolo/postprocess.py 的逻辑）"""
        # 这里只示意；完整 postprocess 在 templates/rk3588_yolo/postprocess.py
        import cv2
        imgsz = self.config.get("imgsz", 640)
        img = cv2.resize(frame, (imgsz, imgsz))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        outputs = self._model.inference(inputs=[img_rgb])

        # 调用 templates 内已实现的 postprocess
        try:
            import sys
            from pathlib import Path
            tpl = Path(__file__).parent.parent / "templates" / "rk3588_yolo"
            sys.path.insert(0, str(tpl))
            from postprocess import yolo11_decode
            ratio = imgsz / max(frame.shape[:2])
            boxes = yolo11_decode(outputs, imgsz, conf, iou, ratio, 0, 0, n_classes=80)
        except Exception as e:
            logger.warning(f"postprocess fallback: {e}")
            boxes = []

        if not boxes:
            return make_detections(xyxy=np.zeros((0, 4)))
        arr = np.array(boxes, dtype=np.float32)
        return make_detections(
            xyxy=arr[:, :4],
            confidence=arr[:, 4],
            class_id=arr[:, 5].astype(int),
        )

    def close(self):
        if self._backend == "rknnlite" and self._model:
            self._model.release()


# ============ 便捷工厂 ============
def create_detector(platform: str, policy: dict, model_path: Optional[str] = None) -> Detector:
    """从 policies/task_policy.yaml 的子树创建 Detector"""
    return Detector(platform=platform, config=policy, model_path=model_path)
