"""algo/cv_classical/measure.py — 单目视觉测量 (★ 电赛 C 题 / E 题核心).

- monocular_distance: 已知尺寸反算距离 D = f*W/P
- PixelPerMetric: 参考物标定 → 测物体实际尺寸
- measure_angle: 最小外接矩形/PCA 主轴角度
- measure_area_real / measure_perimeter_real: 标定后实际面积/周长
- count_objects: 计数（含粘连分离）
- estimate_speed: 帧间位移测速
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray


# ============ 单目测距 ============
def monocular_distance(focal_px: float, real_width_mm: float,
                       pixel_width: float) -> float:
    """相似三角形测距. D = f * W / P (单位 mm).

    focal_px: 标定得的焦距（像素）= (pixel_width_ref * known_distance) / real_width
    """
    if pixel_width <= 0:
        return float("inf")
    return focal_px * real_width_mm / pixel_width


def calibrate_focal(known_distance_mm: float, real_width_mm: float,
                    pixel_width: float) -> float:
    """已知距离 + 实际尺寸 + 像素尺寸 → 反求焦距(像素)"""
    return pixel_width * known_distance_mm / real_width_mm


# ============ 像素当量（参考物法测尺寸）============
@dataclass
class PixelPerMetric:
    """标定: pixels_per_mm = 参考物像素宽 / 参考物实际宽.

    ⚠️ 平面假设：参考物与目标须同平面、同距离、垂直拍摄；
    否则先 undistort + IPM 校正（geometry.ipm_bird_eye）.
    """
    ratio: float    # px per mm

    @classmethod
    def from_reference(cls, ref_pixel_width: float, ref_real_mm: float):
        return cls(ratio=ref_pixel_width / ref_real_mm)

    @classmethod
    def from_chessboard(cls, img: np.ndarray, pattern_size: tuple = (9, 6),
                        square_mm: float = 25.0):
        """棋盘格自动估计 px-per-mm（codex 建议）."""
        gray = to_gray(validate_image(img))
        ok, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not ok:
            return None
        corners = corners.reshape(-1, 2)
        cols = pattern_size[0]
        dists = [np.hypot(*(corners[r * cols + c + 1] - corners[r * cols + c]))
                 for r in range(pattern_size[1]) for c in range(cols - 1)]
        if not dists:
            return None
        return cls(ratio=float(np.mean(dists)) / square_mm)

    def px_to_mm(self, pixels: float) -> float:
        return pixels / self.ratio

    def area_px_to_mm2(self, area_px: float) -> float:
        return area_px / (self.ratio ** 2)


def measure_object_size(contour: np.ndarray, ppm: PixelPerMetric) -> dict:
    """测物体实际尺寸（mm）"""
    rect = cv2.minAreaRect(contour)
    (cx, cy), (w_px, h_px), angle = rect
    return {
        "width_mm": ppm.px_to_mm(w_px),
        "height_mm": ppm.px_to_mm(h_px),
        "area_mm2": ppm.area_px_to_mm2(cv2.contourArea(contour)),
        "perimeter_mm": ppm.px_to_mm(cv2.arcLength(contour, True)),
        "angle_deg": angle,
        "center": (cx, cy),
    }


# ============ 角度测量 ============
def measure_angle_minrect(contour: np.ndarray) -> float:
    """最小外接矩形主轴角度"""
    return cv2.minAreaRect(contour)[2]


def measure_angle_pca(points: np.ndarray) -> float:
    """PCA 主方向角度（度）"""
    pts = points.reshape(-1, 2).astype(np.float32)
    mean, eigvec = cv2.PCACompute(pts, mean=None)
    angle = np.degrees(np.arctan2(eigvec[0, 1], eigvec[0, 0]))
    return float(angle)


def angle_between_lines(line1: Tuple, line2: Tuple) -> float:
    """两直线夹角（line=(x1,y1,x2,y2)）"""
    def vec(l):
        return np.array([l[2] - l[0], l[3] - l[1]], dtype=float)
    v1, v2 = vec(line1), vec(line2)
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


# ============ 面积 / 周长 ============
def measure_area_real(contour: np.ndarray, ppm: PixelPerMetric) -> float:
    return ppm.area_px_to_mm2(cv2.contourArea(contour))


def measure_perimeter_real(contour: np.ndarray, ppm: PixelPerMetric) -> float:
    return ppm.px_to_mm(cv2.arcLength(contour, True))


# ============ 计数 ============
def count_objects(img: np.ndarray, min_area: float = 100,
                  use_watershed: bool = False) -> Tuple[int, list]:
    """计数（可选分水岭分离粘连）. 返回 (count, contours)"""
    gray = to_gray(validate_image(img))
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)

    if use_watershed:
        # 距离变换分离粘连
        dist = cv2.distanceTransform(th, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
        n, _ = cv2.connectedComponents(sure_fg)
        return n - 1, []     # 减背景

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    return len(valid), valid


# ============ 测速 ============
class SpeedEstimator:
    """帧间位移测速（需已知 ppm + fps）"""

    def __init__(self, ppm: PixelPerMetric, fps: float = 30.0):
        self.ppm = ppm
        self.fps = fps
        self._last_pos: Optional[Tuple[float, float]] = None

    def update(self, pos_px: Tuple[float, float]) -> Optional[float]:
        """返回速度 mm/s"""
        if self._last_pos is None:
            self._last_pos = pos_px
            return None
        dx = pos_px[0] - self._last_pos[0]
        dy = pos_px[1] - self._last_pos[1]
        dist_px = np.hypot(dx, dy)
        self._last_pos = pos_px
        return self.ppm.px_to_mm(dist_px) * self.fps   # mm/frame * frame/s = mm/s
