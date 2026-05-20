"""algo/cv_classical/line_follow.py — 巡线 / 循迹 (智能车刚需).

- regression_line: 对二值线做最小二乘回归（OpenMV get_regression 风格）
- center_error: 中线相对画面中心的偏差（喂给 PID）
- detect_line_roi: ROI 下半部分提线 + 角度/偏移
- intersection_detect: 路口/交叉检测
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray


@dataclass
class LineResult:
    cx: float                 # 线中心 x
    cy: float                 # 线中心 y
    angle_deg: float          # 线方向角（相对竖直，正=右偏）
    error: float              # 中心偏差（cx - 画面中心x），喂 PID
    found: bool
    vx: float = 0.0           # 方向向量
    vy: float = 0.0


def regression_line(binary: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """对二值前景点做 fitLine，返回 (vx, vy, x0, y0)"""
    pts = cv2.findNonZero(binary)
    if pts is None or len(pts) < 10:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    return float(vx), float(vy), float(x0), float(y0)


def detect_line(img: np.ndarray,
                roi_top_ratio: float = 0.5,
                dark_line: bool = True,
                thresh: int = 80) -> LineResult:
    """检测循迹线（默认黑线）.

    Args:
        roi_top_ratio: 只看下半部分（0.5 = 下半）
        dark_line: True 黑线白底；False 白线黑底
    """
    img = validate_image(img)
    h, w = img.shape[:2]
    gray = to_gray(img)
    roi_y = int(h * roi_top_ratio)
    roi = gray[roi_y:, :]

    if dark_line:
        _, binary = cv2.threshold(roi, thresh, 255, cv2.THRESH_BINARY_INV)
    else:
        _, binary = cv2.threshold(roi, 255 - thresh, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    reg = regression_line(binary)
    if reg is None:
        return LineResult(cx=w / 2, cy=h, angle_deg=0, error=0, found=False)

    vx, vy, x0, y0 = reg
    cx = x0
    cy = y0 + roi_y
    # 角度：相对竖直方向（vy 通常主导）
    angle = np.degrees(np.arctan2(vx, abs(vy) + 1e-6))
    error = cx - w / 2
    return LineResult(cx=cx, cy=cy, angle_deg=float(angle),
                      error=float(error), found=True, vx=vx, vy=vy)


def detect_line_centroid(img: np.ndarray,
                         roi_top_ratio: float = 0.7,
                         dark_line: bool = True,
                         thresh: int = 80,
                         n_slices: int = 3) -> LineResult:
    """分段质心法（更鲁棒）：把 ROI 切几条横带，各求质心，拟合中线"""
    img = validate_image(img)
    h, w = img.shape[:2]
    gray = to_gray(img)
    roi_y = int(h * roi_top_ratio)
    roi = gray[roi_y:, :]
    rh = roi.shape[0]

    if dark_line:
        _, binary = cv2.threshold(roi, thresh, 255, cv2.THRESH_BINARY_INV)
    else:
        _, binary = cv2.threshold(roi, 255 - thresh, 255, cv2.THRESH_BINARY)

    centroids = []
    slice_h = rh // n_slices
    for i in range(n_slices):
        band = binary[i * slice_h:(i + 1) * slice_h, :]
        M = cv2.moments(band)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = i * slice_h + slice_h / 2 + roi_y
            centroids.append((cx, cy))
    if len(centroids) < 2:
        return LineResult(cx=w / 2, cy=h, angle_deg=0, error=0, found=False)

    pts = np.array(centroids, dtype=np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    cx_bottom = centroids[-1][0]
    angle = np.degrees(np.arctan2(float(vx), abs(float(vy)) + 1e-6))
    return LineResult(cx=float(cx_bottom), cy=float(centroids[-1][1]),
                      angle_deg=float(angle), error=float(cx_bottom - w / 2),
                      found=True, vx=float(vx), vy=float(vy))


def is_intersection(img: np.ndarray, roi_top_ratio: float = 0.5,
                    dark_line: bool = True, thresh: int = 80,
                    coverage_th: float = 0.4) -> bool:
    """路口检测：ROI 内前景占比超阈值视为路口/横线"""
    img = validate_image(img)
    h = img.shape[0]
    gray = to_gray(img)
    roi = gray[int(h * roi_top_ratio):, :]
    if dark_line:
        _, b = cv2.threshold(roi, thresh, 255, cv2.THRESH_BINARY_INV)
    else:
        _, b = cv2.threshold(roi, 255 - thresh, 255, cv2.THRESH_BINARY)
    return (cv2.countNonZero(b) / b.size) > coverage_th
