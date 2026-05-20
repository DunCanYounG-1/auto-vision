#!/usr/bin/env python3
"""algo/pose.py — 关键点姿态估计 (P1-3).

复用 Ultralytics YOLO11-pose (COCO 17 关键点) + RKNN/TRT 后端.
统一输出 sv.KeyPoints + Detections.

参考: https://docs.ultralytics.com/tasks/pose/
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np

from .base import DetectorBase, make_detections, HAS_SUPERVISION

logger = logging.getLogger("auto_vision.algo.pose")


# COCO 17 关键点骨架（用于绘制）
COCO_17_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),                # 上肢
    (11, 13), (13, 15), (12, 14), (14, 16),         # 下肢
    (5, 6), (11, 12), (5, 11), (6, 12),             # 躯干
    (0, 1), (0, 2), (1, 3), (2, 4),                 # 面部
]
COCO_17_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class PoseEstimator(DetectorBase):
    """YOLO-pose 统一入口"""

    PLATFORM_CAPABILITY = {
        "k230":     {"max_imgsz": 320, "models": ["yolo11n-pose"], "format": "kmodel"},
        "maixcam":  {"max_imgsz": 320, "models": ["yolo11n-pose"], "format": "cvimodel"},
        "maixcam2": {"max_imgsz": 640, "models": ["yolo11n-pose", "yolo11s-pose"], "format": "axmodel"},
        "rk3588":   {"max_imgsz": 640, "models": ["yolo11n-pose", "yolo11s-pose", "yolo11m-pose"], "format": "rknn"},
        "jetson_orin_nano_super": {"max_imgsz": 1280,
                                    "models": ["yolo11n-pose", "yolo11s-pose", "yolo11m-pose", "yolo11l-pose"],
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
            logger.warning("No model_path; predict() returns empty")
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
            logger.info(f"[{self.platform}] PC 端不能推理板端 pose 模型；用 adapter 生成模板")

    def predict(self, frame: np.ndarray, conf: float = 0.25, **kwargs):
        """返回 sv.Detections（含 data['keypoints'] = (N, K, 3) 数组）"""
        if self._backend == "ultralytics":
            return self._predict_ultralytics(frame, conf)
        elif self._backend == "rknnlite":
            return self._predict_rknn(frame, conf)
        return make_detections(xyxy=np.zeros((0, 4)))

    def _predict_ultralytics(self, frame, conf):
        results = self._model.predict(frame, conf=conf,
                                       imgsz=self.config.get("imgsz", 640),
                                       verbose=False)
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return make_detections(xyxy=np.zeros((0, 4)))

        xyxy = r.boxes.xyxy.cpu().numpy()
        conf_arr = r.boxes.conf.cpu().numpy()
        cls_arr = r.boxes.cls.cpu().numpy().astype(int)
        keypoints = None
        if r.keypoints is not None:
            keypoints = r.keypoints.data.cpu().numpy()    # (N, 17, 3) x,y,conf

        if HAS_SUPERVISION:
            import supervision as sv
            det = sv.Detections(
                xyxy=xyxy, confidence=conf_arr, class_id=cls_arr,
                data={"keypoints": keypoints} if keypoints is not None else {},
            )
            return det
        return make_detections(xyxy=xyxy, confidence=conf_arr, class_id=cls_arr,
                                data={"keypoints": keypoints})

    def _predict_rknn(self, frame, conf):
        """RKNN pose 推理（完整 keypoint 解码请参考 rknn_model_zoo/examples/yolo11_pose）"""
        warnings.warn("RKNN pose 完整解码请用 rknn_model_zoo/examples/yolo11_pose 实现")
        return make_detections(xyxy=np.zeros((0, 4)))


# ============ 辅助：绘制骨架 ============
def draw_skeleton(img: np.ndarray, keypoints: np.ndarray,
                    skeleton: list = COCO_17_SKELETON,
                    kp_conf_th: float = 0.3) -> np.ndarray:
    """keypoints: (K, 3) x,y,conf"""
    import cv2
    out = img.copy()
    # 关键点
    for x, y, c in keypoints:
        if c >= kp_conf_th:
            cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), -1)
    # 骨架连线
    for a, b in skeleton:
        if a < len(keypoints) and b < len(keypoints):
            xa, ya, ca = keypoints[a]
            xb, yb, cb = keypoints[b]
            if ca >= kp_conf_th and cb >= kp_conf_th:
                cv2.line(out, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 255), 2)
    return out


def draw_pose_detections(img: np.ndarray, detections) -> np.ndarray:
    """绘制所有人物 + 骨架"""
    if not hasattr(detections, "data") or "keypoints" not in (detections.data or {}):
        return img
    kp_all = detections.data["keypoints"]
    if kp_all is None:
        return img
    out = img.copy()
    for kp in kp_all:
        out = draw_skeleton(out, kp)
    return out
