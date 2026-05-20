"""algo/cv_classical/filters.py — 滤波 / 直方图 / 颜色空间.

P0 必备: Gauss / Median / Bilateral / CLAHE / 直方图均衡 / HSV/LAB 阈值
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


# ============ 滤波 ============
def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 0) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def median_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """适合椒盐噪声"""
    return cv2.medianBlur(img, ksize)


def bilateral_filter(img: np.ndarray, d: int = 9,
                       sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """保边平滑，速度较慢"""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def box_filter(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.blur(img, (ksize, ksize))


# ============ 直方图 / 增强 ============
def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """彩色图也支持：YUV 通道 Y 做均衡"""
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    yuv[..., 0] = cv2.equalizeHist(yuv[..., 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def clahe(img: np.ndarray, clip_limit: float = 3.0,
            tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization"""
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    if img.ndim == 2:
        return cl.apply(img)
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    yuv[..., 0] = cl.apply(yuv[..., 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def gamma_correct(img: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    inv = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, lut)


# ============ 颜色空间 / 阈值分割 ============
def to_hsv(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)


def to_lab(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)


def hsv_mask(img_bgr: np.ndarray, lower_hsv: tuple, upper_hsv: tuple) -> np.ndarray:
    """HSV 阈值取颜色 mask. lower/upper = (H[0-179], S[0-255], V[0-255])"""
    hsv = to_hsv(img_bgr)
    return cv2.inRange(hsv, np.array(lower_hsv), np.array(upper_hsv))


def threshold(img: np.ndarray, thresh: int = 127, maxval: int = 255,
                type: int = cv2.THRESH_BINARY) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, out = cv2.threshold(gray, thresh, maxval, type)
    return out


def otsu(img: np.ndarray) -> tuple:
    """自动阈值"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out, thr


def adaptive_threshold(img: np.ndarray, block_size: int = 11, C: int = 2) -> np.ndarray:
    """适合光照不均"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, block_size, C)


# ============ 直方图反投影 / CamShift ============
def histogram_backprojection(target_img: np.ndarray, model_roi: np.ndarray) -> np.ndarray:
    """根据 ROI 颜色直方图在 target_img 中找相似区域"""
    hsv_model = cv2.cvtColor(model_roi, cv2.COLOR_BGR2HSV)
    hsv_target = cv2.cvtColor(target_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_model], [0, 1], None, [180, 256], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
    dst = cv2.calcBackProject([hsv_target], [0, 1], hist, [0, 180, 0, 256], 1)
    return dst


def camshift_track(probability_map: np.ndarray, track_window: tuple) -> tuple:
    """基于 backprojection 的 CamShift 跟踪，单目标 ROI 优化"""
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
    ret, track_window = cv2.CamShift(probability_map, track_window, crit)
    return ret, track_window
