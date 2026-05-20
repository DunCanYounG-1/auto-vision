"""algo/cv_classical/trackers.py — 经典单目标追踪器 (KCF/CSRT/MOSSE/MIL) + 动态 ROI.

补 motion.py 之外的 cv2.Tracker 系列（E 题/瞄准/云台追踪刚需）.
含动态 ROI 追踪器（锁定缩小、丢失放大）— grok 指出的国一技巧.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, has_cv_feature

logger = logging.getLogger("auto_vision.cv_classical.trackers")


def _make_tracker(kind: str):
    """兼容 OpenCV 4.5+ 主线 / legacy 命名"""
    kind = kind.lower()
    factories = {
        "kcf":  ["TrackerKCF_create"],
        "csrt": ["TrackerCSRT_create"],
        "mil":  ["TrackerMIL_create"],
        "mosse": ["legacy.TrackerMOSSE_create", "TrackerMOSSE_create"],
        "boosting": ["legacy.TrackerBoosting_create"],
        "medianflow": ["legacy.TrackerMedianFlow_create"],
        "tld": ["legacy.TrackerTLD_create"],
    }
    for attr in factories.get(kind, []):
        obj = cv2
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
            return obj()
        except AttributeError:
            continue
    raise RuntimeError(f"tracker {kind} 不可用（需 opencv-contrib for csrt/mosse）")


class ObjectTracker:
    """单目标追踪器统一封装"""

    def __init__(self, kind: str = "csrt"):
        self.kind = kind
        self._tracker = None
        self._ok = False
        self._bbox = None

    def init(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]):
        """bbox = (x, y, w, h)"""
        frame = validate_image(frame)
        self._tracker = _make_tracker(self.kind)
        self._ok = self._tracker.init(frame, tuple(bbox))
        self._bbox = bbox
        return self._ok

    def update(self, frame: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
        if self._tracker is None:
            return False, None
        ok, bbox = self._tracker.update(validate_image(frame))
        self._ok = ok
        if ok:
            self._bbox = tuple(int(v) for v in bbox)
        return ok, (self._bbox if ok else None)

    @property
    def center(self) -> Optional[Tuple[float, float]]:
        if self._bbox is None:
            return None
        x, y, w, h = self._bbox
        return (x + w / 2, y + h / 2)


# ============ 动态 ROI 追踪器 (grok 国一技巧) ============
@dataclass
class DynamicROIState:
    bbox: Optional[Tuple[int, int, int, int]] = None
    lost_count: int = 0
    locked: bool = False


class DynamicROITracker:
    """锁定时缩小搜索框提速；丢失时逐步放大重搜.

    用法（配合 detector 回调）:
        t = DynamicROITracker(detect_fn=my_blob_detector)
        bbox, locked = t.step(frame)
    detect_fn(frame_or_roi) → (x,y,w,h) or None
    """

    def __init__(self, detect_fn,
                 max_lost: int = 10,
                 roi_margin: float = 0.5,
                 full_search_every: int = 15):
        self.detect_fn = detect_fn
        self.max_lost = max_lost
        self.roi_margin = roi_margin
        self.full_search_every = full_search_every
        self.state = DynamicROIState()
        self._frame_count = 0

    def step(self, frame: np.ndarray):
        """返回 (bbox or None, locked: bool)"""
        frame = validate_image(frame)
        h, w = frame.shape[:2]
        self._frame_count += 1

        # 锁定中 → 在扩展 ROI 内搜（提速）
        if self.state.locked and self.state.bbox is not None:
            bx, by, bw, bh = self.state.bbox
            mx, my = int(bw * self.roi_margin), int(bh * self.roi_margin)
            rx1 = max(0, bx - mx); ry1 = max(0, by - my)
            rx2 = min(w, bx + bw + mx); ry2 = min(h, by + bh + my)
            roi = frame[ry1:ry2, rx1:rx2]
            det = self.detect_fn(roi)
            if det is not None:
                dx, dy, dw, dh = det
                self.state.bbox = (rx1 + dx, ry1 + dy, dw, dh)
                self.state.lost_count = 0
                return self.state.bbox, True
            else:
                self.state.lost_count += 1
                if self.state.lost_count > self.max_lost:
                    self.state.locked = False
                return None, False

        # 未锁定 → 全图搜
        det = self.detect_fn(frame)
        if det is not None:
            self.state.bbox = tuple(det)
            self.state.locked = True
            self.state.lost_count = 0
            return self.state.bbox, True
        return None, False


AVAILABLE_TRACKERS = ["kcf", "csrt", "mil", "mosse"]


def list_available_trackers() -> list:
    """探测当前 OpenCV 可用的追踪器"""
    out = []
    for k in AVAILABLE_TRACKERS:
        try:
            _make_tracker(k)
            out.append(k)
        except Exception:
            pass
    return out
