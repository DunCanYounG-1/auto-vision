#!/usr/bin/env python3
"""algo/tracking.py — 多目标跟踪统一插件（BoxMOT adapter）.

R3 决策：直接复用 BoxMOT (mikel-brostrom/boxmot) 的 ByteTrack / BoT-SORT / OC-SORT，
低端平台用自实现 roi_centroid lite（BoxMOT 依赖 lap/scipy 太重，K230/MaixCAM 跑不了）.
"""

from __future__ import annotations

import logging
import warnings
from collections import deque
from typing import Optional

import numpy as np

from .base import TrackerBase, make_detections, HAS_SUPERVISION

logger = logging.getLogger("auto_vision.algo.tracking")


class Tracker(TrackerBase):
    """统一 tracker 入口"""

    PLATFORM_CAPABILITY = {
        "k230":     {"backends": ["roi_centroid"]},
        "maixcam":  {"backends": ["roi_centroid"]},
        "maixcam2": {"backends": ["roi_centroid", "bytetrack"]},
        "rk3588":   {"backends": ["bytetrack", "botsort", "ocsort"]},
        "jetson_orin_nano_super": {"backends": ["bytetrack", "botsort", "ocsort", "botsort_reid"]},
        "pc":       {"backends": ["bytetrack", "botsort", "ocsort", "botsort_reid", "roi_centroid"]},
    }

    def __init__(self, platform: str = "pc", config: Optional[dict] = None):
        super().__init__(platform, config or {})
        self.backend_name = self.config.get("tracker", "bytetrack")
        # 检查 backend 是否在 capability 内
        cap = self.PLATFORM_CAPABILITY.get(platform, {})
        allowed = cap.get("backends", [])
        if allowed and self.backend_name not in allowed:
            warnings.warn(
                f"[Tracker] {self.backend_name} not allowed on {platform} "
                f"(allowed={allowed}), fallback to {allowed[0]}"
            )
            self.backend_name = allowed[0]

        self._tracker = self._build()

    def _build(self):
        """构造具体 tracker 后端"""
        if self.backend_name == "roi_centroid":
            return ROICentroidTracker(
                max_lost=self.config.get("max_lost", 30),
                iou_threshold=self.config.get("iou_threshold", 0.3),
            )

        # BoxMOT 系列（兼容 v17 和 v18 API）
        try:
            from boxmot.trackers import ByteTrack, BotSort, OcSort
        except ImportError:
            warnings.warn("boxmot 未装或 API 不兼容；回退到 roi_centroid")
            return ROICentroidTracker()

        try:
            if self.backend_name == "bytetrack":
                return ByteTrack(
                    track_thresh=self.config.get("track_thresh", 0.45),
                    match_thresh=self.config.get("match_thresh", 0.8),
                    track_buffer=self.config.get("track_buffer", 30),
                )
            elif self.backend_name == "botsort":
                return BotSort(
                    reid_weights=None,
                    device=self.config.get("device", "cpu"),
                    half=False,
                )
            elif self.backend_name == "ocsort":
                return OcSort()
            elif self.backend_name == "botsort_reid":
                reid_weights = self.config.get("reid_model", "osnet_x0_25_msmt17.pt")
                return BotSort(
                    reid_weights=reid_weights,
                    device=self.config.get("device", "cuda:0"),
                    half=True,
                )
            else:
                warnings.warn(f"unknown backend {self.backend_name}, fallback to roi_centroid")
                return ROICentroidTracker()
        except Exception as e:
            warnings.warn(f"BoxMOT init fail ({e}); fallback to roi_centroid")
            return ROICentroidTracker()

    def update(self, detections, frame=None):
        """输入 sv.Detections / DetectionsCompat → 输出含 tracker_id 的同类型"""
        if detections is None or len(detections) == 0:
            return detections

        if isinstance(self._tracker, ROICentroidTracker):
            return self._tracker.update(detections)

        # BoxMOT 接口：array of [x1, y1, x2, y2, conf, cls] → array with tracker_id
        import numpy as np
        N = len(detections)
        det_arr = np.column_stack([
            detections.xyxy,
            detections.confidence if detections.confidence is not None else np.ones(N),
            detections.class_id if detections.class_id is not None else np.zeros(N),
        ])
        try:
            tracks = self._tracker.update(det_arr, frame if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8))
        except Exception as e:
            logger.warning(f"boxmot update fail ({e}); returning input as-is")
            return detections

        if tracks is None or len(tracks) == 0:
            return detections

        # tracks: array [x1, y1, x2, y2, id, conf, cls, ...]
        new_xyxy = tracks[:, :4]
        new_tracker_id = tracks[:, 4].astype(int)
        new_conf = tracks[:, 5] if tracks.shape[1] >= 6 else None
        new_cls = tracks[:, 6].astype(int) if tracks.shape[1] >= 7 else None

        return make_detections(
            xyxy=new_xyxy,
            confidence=new_conf,
            class_id=new_cls,
            tracker_id=new_tracker_id,
        )


# ============ ROI Centroid Tracker（K230 / MaixCAM 用）============
class ROICentroidTracker:
    """轻量 centroid tracker，无 lap/scipy 依赖.

    思路：每帧把新检测的 centroid 与历史 active tracks 用 IoU/距离匹配。
    """

    def __init__(self, max_lost: int = 30, iou_threshold: float = 0.3):
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold
        self.next_id = 1
        self.tracks = {}   # id -> dict(xyxy, lost, ...)

    @staticmethod
    def _iou(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        aa = (a[2] - a[0]) * (a[3] - a[1])
        ba = (b[2] - b[0]) * (b[3] - b[1])
        return inter / max(aa + ba - inter, 1e-6)

    def update(self, detections):
        new_ids = np.zeros(len(detections), dtype=int) - 1
        used = set()
        for i, box in enumerate(detections.xyxy):
            # 找 IoU 最大的 active track
            best_id, best_iou = -1, 0
            for tid, t in self.tracks.items():
                if tid in used:
                    continue
                iou = self._iou(box, t["xyxy"])
                if iou > best_iou:
                    best_iou, best_id = iou, tid
            if best_iou >= self.iou_threshold:
                new_ids[i] = best_id
                self.tracks[best_id]["xyxy"] = box
                self.tracks[best_id]["lost"] = 0
                used.add(best_id)
            else:
                new_ids[i] = self.next_id
                self.tracks[self.next_id] = {"xyxy": box, "lost": 0}
                self.next_id += 1

        # 老化未匹配上的 track
        for tid in list(self.tracks.keys()):
            if tid not in used:
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost:
                    del self.tracks[tid]

        # 输出含 tracker_id 的同结构
        return make_detections(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            tracker_id=new_ids,
        )
