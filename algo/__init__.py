"""algo/ — 算法插件包.

P0 深度学习算法（统一 supervision.Detections）：
    from algo import Detector, Tracker, OCRPipeline

经典 CV 算法库（60+ 算法，含 IPM 逆透视）：
    from algo import cv_classical
    cvc = cv_classical                  # 简化
    cvc.geometry.ipm_bird_eye(img, ...)
    cvc.lane.detect_lane(img, platform="rk3588")
    cvc.motion.farneback_flow(...)
"""
from .base import (
    AlgoBase, DetectorBase, TrackerBase, OCRBase,
    make_detections, HAS_SUPERVISION,
)
from .detection import Detector
from .tracking import Tracker
from .ocr import OCRPipeline
# P1 新增（pose/segmentation/classification/face_pipeline）
from .pose import PoseEstimator
from .segmentation import Segmenter
from .classification import Classifier, ClassificationResult
from .face_pipeline import FacePipeline, FaceDatabase, FaceIdentity
from . import cv_classical   # ★ R4 经典 CV 子包

__all__ = [
    "AlgoBase", "DetectorBase", "TrackerBase", "OCRBase",
    "Detector", "Tracker", "OCRPipeline",
    # P1
    "PoseEstimator", "Segmenter", "Classifier", "ClassificationResult",
    "FacePipeline", "FaceDatabase", "FaceIdentity",
    "make_detections", "HAS_SUPERVISION",
    "cv_classical",
]
