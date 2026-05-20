"""algo/cv_classical/laser.py — 激光光斑 / 靶心检测 (★ E 题瞄准).

- detect_laser_spot: 红/绿/蓝紫激光光斑（高亮 + 颜色）
- detect_target_center: 靶心（同心圆 / 最亮点 / 十字）
- aim_error: 光斑→靶心偏差（喂云台 PID）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray
from . import shapes as _shapes


@dataclass
class Spot:
    cx: float
    cy: float
    radius: float
    area: float
    found: bool


# 激光颜色 HSV（含高 V 高亮要求）
LASER_HSV = {
    "red":    [((0, 50, 200), (10, 255, 255)), ((170, 50, 200), (179, 255, 255))],
    "green":  [((40, 50, 200), (85, 255, 255))],
    "blue":   [((100, 50, 200), (130, 255, 255))],
    "purple": [((125, 50, 180), (160, 255, 255))],   # 蓝紫激光（E 题）
}


def detect_laser_spot(img: np.ndarray, color: str = "red",
                      min_area: int = 3, max_area: int = 5000,
                      custom_hsv: Optional[list] = None) -> Spot:
    """检测激光光斑：高亮 + 颜色双约束 + 最小外接圆.

    custom_hsv: 用户自定义 [((lo),(hi)),...] 覆盖预设.
                不同相机白平衡下务必现场取色传入，避免预设失效（codex 提醒）.
    """
    img = validate_image(img, gray_ok=False)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ranges = custom_hsv if custom_hsv else LASER_HSV.get(color, LASER_HSV["red"])
    mask = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
    if not valid:
        return Spot(0, 0, 0, 0, False)
    # 取最亮/最大
    c = max(valid, key=cv2.contourArea)
    (x, y), r = cv2.minEnclosingCircle(c)
    return Spot(cx=float(x), cy=float(y), radius=float(r),
                area=float(cv2.contourArea(c)), found=True)


def detect_laser_brightest(img: np.ndarray, blur: int = 5) -> Spot:
    """无颜色约束：找全图最亮点（适合暗背景单激光）"""
    gray = to_gray(validate_image(img))
    gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    _, max_val, _, max_loc = cv2.minMaxLoc(gray)
    if max_val < 200:
        return Spot(0, 0, 0, 0, False)
    return Spot(cx=float(max_loc[0]), cy=float(max_loc[1]),
                radius=2.0, area=4.0, found=True)


def detect_target_center(img: np.ndarray, method: str = "concentric") -> Optional[Tuple[float, float]]:
    """靶心检测.
    method: 'concentric'（同心圆中心）/ 'darkest'（最暗中心点）/ 'cross'（十字交点）
    """
    if method == "concentric":
        res = _shapes.detect_concentric_circles(img)
        return res["center"] if res else None
    if method == "cross":
        return _shapes.detect_cross(img)
    if method == "darkest":
        gray = to_gray(validate_image(img))
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(gray)
        return (float(min_loc[0]), float(min_loc[1]))
    return None


def aim_error(spot: Spot, target: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """光斑 → 靶心的偏差 (dx, dy)，喂二维云台 PID.
    正 dx = 光斑在靶心右侧（云台需左转）.
    """
    if not spot.found:
        return None
    return (spot.cx - target[0], spot.cy - target[1])


def draw_aim(img: np.ndarray, spot: Spot, target: Optional[Tuple[float, float]]) -> np.ndarray:
    out = img.copy()
    if spot.found:
        cv2.circle(out, (int(spot.cx), int(spot.cy)), int(max(spot.radius, 3)), (0, 0, 255), 2)
        cv2.drawMarker(out, (int(spot.cx), int(spot.cy)), (0, 0, 255),
                       cv2.MARKER_CROSS, 12, 1)
    if target:
        cv2.drawMarker(out, (int(target[0]), int(target[1])), (0, 255, 0),
                       cv2.MARKER_TILTED_CROSS, 16, 2)
        if spot.found:
            cv2.line(out, (int(spot.cx), int(spot.cy)),
                     (int(target[0]), int(target[1])), (255, 255, 0), 1)
    return out
