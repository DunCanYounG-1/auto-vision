#!/usr/bin/env python3
"""algo/base.py — 算法插件抽象基类.

设计原则（来自 R3 与 codex 红线）：
- 输出统一对齐 supervision.Detections
- 平台 capability 不满足时 warning + 降级，不崩
- 不在 base 层做巨类，每子类负责自己平台分支

输出统一 Schema:
    Detections (来自 supervision):
        xyxy        : (N, 4) float
        confidence  : (N,) float
        class_id    : (N,) int
        tracker_id  : (N,) int | None
        mask        : (N, H, W) bool | None
        data        : dict[str, Any]  (扩展槽，OCR 用 text)
"""

from __future__ import annotations

import abc
import logging
import warnings
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("auto_vision.algo")

# 软依赖：supervision 在 PC 上必装，板端可能没有
try:
    import supervision as sv
    HAS_SUPERVISION = True
except ImportError:
    HAS_SUPERVISION = False
    sv = None


# ============ 兼容数据结构（板端无 supervision 时用）============
@dataclass
class DetectionsCompat:
    """与 supervision.Detections 字段对齐的轻量结构（板端用）"""
    xyxy: Any                     # numpy array (N, 4)
    confidence: Any = None        # (N,)
    class_id: Any = None          # (N,)
    tracker_id: Any = None        # (N,)
    mask: Any = None              # (N, H, W) bool
    data: Optional[dict] = None   # 扩展槽，如 OCR text

    def __len__(self):
        return 0 if self.xyxy is None else len(self.xyxy)


def make_detections(xyxy, confidence=None, class_id=None, tracker_id=None, mask=None, data=None):
    """工厂：优先用 supervision.Detections，板端 fallback 到 DetectionsCompat"""
    if HAS_SUPERVISION:
        return sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            tracker_id=tracker_id,
            mask=mask,
            data=data or {},
        )
    return DetectionsCompat(xyxy=xyxy, confidence=confidence, class_id=class_id,
                            tracker_id=tracker_id, mask=mask, data=data)


# ============ 抽象基类 ============
class AlgoBase(abc.ABC):
    """所有 algo 插件共享接口"""

    PLATFORM_CAPABILITY: dict = {}   # 子类必须覆盖

    def __init__(self, platform: str, config: dict):
        self.platform = platform
        self.config = config
        self._enforce_capability()

    def _enforce_capability(self):
        """codex 红线：capability 不满足 → warning + 降档，不崩"""
        cap = self.PLATFORM_CAPABILITY.get(self.platform)
        if cap is None:
            logger.warning(f"[{self.__class__.__name__}] platform {self.platform} not in capability table; running anyway")
            return

        # imgsz 超界 → 降到 max
        cfg_imgsz = self.config.get("imgsz")
        max_imgsz = cap.get("max_imgsz")
        if cfg_imgsz and max_imgsz and cfg_imgsz > max_imgsz:
            warnings.warn(
                f"[{self.__class__.__name__}] imgsz={cfg_imgsz} > max {max_imgsz} on {self.platform}, "
                f"clamping to {max_imgsz}"
            )
            self.config["imgsz"] = max_imgsz

        # 模型超界 → 降档（"*" 通配符 = 允许任何）
        cfg_model = self.config.get("model")
        allow_models = cap.get("models", [])
        if allow_models and cfg_model and "*" not in allow_models and cfg_model not in allow_models:
            fallback = allow_models[0]
            warnings.warn(
                f"[{self.__class__.__name__}] model={cfg_model} not allowed on {self.platform} "
                f"(allowed={allow_models}), fallback to {fallback}"
            )
            self.config["model"] = fallback

    @abc.abstractmethod
    def predict(self, frame, **kwargs):
        """输入 BGR ndarray，输出 sv.Detections 或 DetectionsCompat"""
        raise NotImplementedError


class DetectorBase(AlgoBase):
    """检测器基类"""
    pass


class TrackerBase(AlgoBase):
    """跟踪器基类（输入 Detections，输出含 tracker_id 的 Detections）"""

    @abc.abstractmethod
    def update(self, detections, frame=None):
        raise NotImplementedError

    def predict(self, frame, **kwargs):
        # Tracker 一般通过 update() 调用，predict() 是兼容方法
        raise NotImplementedError("use update(detections) instead")


class OCRBase(AlgoBase):
    """OCR 两阶段 pipeline 基类"""

    @abc.abstractmethod
    def detect_text(self, frame):
        """文本检测：返回 quadrilateral boxes"""
        raise NotImplementedError

    @abc.abstractmethod
    def recognize(self, crops):
        """字符识别：输入 list[ndarray]，返回 list[str]"""
        raise NotImplementedError

    def predict(self, frame, **kwargs):
        """两阶段一起：返回 Detections，text 在 data['text']"""
        boxes = self.detect_text(frame)
        if boxes is None or len(boxes) == 0:
            return make_detections(xyxy=[])
        # 裁出文本框做识别
        import numpy as np
        crops = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            crops.append(frame[y1:y2, x1:x2])
        texts = self.recognize(crops)
        return make_detections(
            xyxy=np.array([b[:4] for b in boxes], dtype=float),
            data={"text": texts},
        )
