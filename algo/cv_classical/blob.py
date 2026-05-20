"""algo/cv_classical/blob.py — 色块分析 (OpenMV find_blobs 风格).

★ 电赛最高频算法。封装成 Blob 对象列表，对齐 OpenMV API:
    cx/cy 中心, area 面积, rect bbox, rotation 主轴角, density 占空比, code 颜色标签

用法:
    blobs = find_blobs(img, [(0,50,50)], [(10,255,255)])      # HSV 红色
    biggest = max(blobs, key=lambda b: b.area)                # 找最大色块
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image


@dataclass
class Blob:
    cx: float
    cy: float
    x: int
    y: int
    w: int
    h: int
    area: int            # 像素数
    rotation: float      # 主轴角度（度）
    density: float       # area / bbox_area 占空比
    contour: np.ndarray
    code: int = 0        # 颜色标签（多颜色时区分）

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.cx, self.cy)


def find_blobs(img: np.ndarray,
               lower_hsv: Tuple[int, int, int],
               upper_hsv: Tuple[int, int, int],
               pixels_threshold: int = 100,
               area_threshold: int = 100,
               merge: bool = False,
               code: int = 0) -> List[Blob]:
    """HSV 阈值找色块.

    Args:
        lower_hsv/upper_hsv: H[0-179] S[0-255] V[0-255]
        pixels_threshold: 最小像素数过滤
        area_threshold: 最小 bbox 面积过滤
        merge: True 时膨胀合并邻近色块
    """
    img = validate_image(img, gray_ok=False)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower_hsv), np.array(upper_hsv))
    # 形态学清理
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if merge:
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        area = int(cv2.contourArea(c))
        if area < pixels_threshold:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w * h < area_threshold:
            continue
        M = cv2.moments(c)
        cx = M["m10"] / M["m00"] if M["m00"] else x + w / 2
        cy = M["m01"] / M["m00"] if M["m00"] else y + h / 2
        # 主轴角
        rot = 0.0
        if len(c) >= 5:
            (_, _), (_, _), rot = cv2.fitEllipse(c)
        density = area / max(w * h, 1)
        blobs.append(Blob(cx=cx, cy=cy, x=x, y=y, w=w, h=h, area=area,
                          rotation=rot, density=density, contour=c, code=code))
    return blobs


def find_blobs_multi(img: np.ndarray,
                     color_ranges: List[Tuple[tuple, tuple]],
                     **kwargs) -> List[Blob]:
    """多颜色一次找，code 字段区分颜色索引"""
    out = []
    for i, (lo, hi) in enumerate(color_ranges):
        out.extend(find_blobs(img, lo, hi, code=i, **kwargs))
    return out


def biggest_blob(blobs: List[Blob]) -> Optional[Blob]:
    return max(blobs, key=lambda b: b.area) if blobs else None


def sort_blobs(blobs: List[Blob], by: str = "area", reverse: bool = True) -> List[Blob]:
    """by: area / cx / cy / density"""
    return sorted(blobs, key=lambda b: getattr(b, by), reverse=reverse)


def blob_centroid_error(blob: Blob, frame_shape: Tuple[int, int]) -> Tuple[float, float]:
    """色块中心 vs 画面中心的偏差（用于云台/小车闭环）.
    返回 (dx, dy)，正值表示色块在中心右/下方.
    """
    h, w = frame_shape[:2]
    return (blob.cx - w / 2, blob.cy - h / 2)


def draw_blobs(img: np.ndarray, blobs: List[Blob],
               colors: Optional[list] = None) -> np.ndarray:
    out = img.copy()
    for i, b in enumerate(blobs):
        color = (colors[i] if colors and i < len(colors) else (0, 255, 0))
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), color, 2)
        cv2.circle(out, (int(b.cx), int(b.cy)), 3, (0, 0, 255), -1)
        cv2.putText(out, f"{b.area}", (b.x, b.y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out


# ============ 预设颜色阈值（HSV）============
HSV_PRESETS = {
    "red1":   ((0, 80, 80), (10, 255, 255)),
    "red2":   ((170, 80, 80), (179, 255, 255)),    # 红色跨 0，需两段
    "orange": ((11, 80, 80), (25, 255, 255)),
    "yellow": ((26, 80, 80), (34, 255, 255)),
    "green":  ((35, 80, 80), (77, 255, 255)),
    "cyan":   ((78, 80, 80), (99, 255, 255)),
    "blue":   ((100, 80, 80), (124, 255, 255)),
    "purple": ((125, 80, 80), (155, 255, 255)),
    "black":  ((0, 0, 0), (179, 255, 60)),
    "white":  ((0, 0, 200), (179, 40, 255)),
}


def find_color(img: np.ndarray, color_name: str, **kwargs) -> List[Blob]:
    """按预设颜色名找色块（red 自动合并两段）"""
    if color_name == "red":
        return (find_blobs(img, *HSV_PRESETS["red1"], **kwargs)
                + find_blobs(img, *HSV_PRESETS["red2"], **kwargs))
    if color_name not in HSV_PRESETS:
        raise ValueError(f"unknown color {color_name}; have {list(HSV_PRESETS)}")
    lo, hi = HSV_PRESETS[color_name]
    return find_blobs(img, lo, hi, **kwargs)
