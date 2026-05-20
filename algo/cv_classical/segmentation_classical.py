"""algo/cv_classical/segmentation_classical.py — 经典分割.

P0: 阈值/距离变换
P1: Watershed / GrabCut / 颜色分割
P2: SLIC superpixel（需 contrib）
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from . import morphology as _morph
from ._utils import capability_gate, validate_image


# ============ Watershed ============
def watershed_auto(image: np.ndarray) -> np.ndarray:
    """自动 watershed 流程：otsu + distance + markers"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.7 * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)
    return markers


def watershed_with_markers(image: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """手动指定 markers"""
    return cv2.watershed(image, markers)


# ============ GrabCut (heavy, K230/MaixCAM 自动跳过) ============
@capability_gate("heavy_motion", heavy_imgsz=720)   # 复用 heavy_motion 作 grabcut 重型标识
def grabcut(image: np.ndarray, rect: Tuple[int, int, int, int],
              iter_count: int = 5) -> np.ndarray:
    """rect = (x, y, w, h) 前景框，返回 mask (0/1)"""
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, rect, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_RECT)
    return np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)


# ============ 颜色分割 ============
def color_segment_hsv(image: np.ndarray, lower_hsv: tuple, upper_hsv: tuple,
                        cleanup: bool = True) -> np.ndarray:
    """通过 HSV 范围出 mask，自动形态学清理"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower_hsv), np.array(upper_hsv))
    if cleanup:
        mask = _morph.opening(mask, 3)
        mask = _morph.closing(mask, 5)
    return mask


# ============ MeanShift 分割 ============
def mean_shift_segment(image: np.ndarray, sp: int = 10, sr: int = 30) -> np.ndarray:
    """pyrMeanShiftFiltering 简化色彩、加强分割"""
    return cv2.pyrMeanShiftFiltering(image, sp, sr)


# ============ 距离变换 + 局部极大值 → 分割粒子 ============
def watershed_blobs(binary: np.ndarray) -> np.ndarray:
    """适合圆形粒子（如细胞 / 颗粒）"""
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    n_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[binary == 0] = 0
    color = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    return cv2.watershed(color, markers)
