"""algo/cv_classical/edges.py — 边缘检测.

P0 必备: Canny / Sobel / Laplacian / Scharr
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def canny(img: np.ndarray, low: int = 50, high: int = 150,
            aperture_size: int = 3, l2_gradient: bool = False) -> np.ndarray:
    """Canny 边缘. 输入灰度或 BGR.

    经验：先 GaussianBlur，再 Canny。
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high, apertureSize=aperture_size,
                       L2gradient=l2_gradient)


def auto_canny(img: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """自动选阈值的 Canny（根据中值）"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    v = np.median(gray)
    lo = int(max(0, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lo, hi)


def sobel(img: np.ndarray, dx: int = 1, dy: int = 0, ksize: int = 3) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grad = cv2.Sobel(gray, cv2.CV_64F, dx, dy, ksize=ksize)
    return cv2.convertScaleAbs(grad)


def sobel_xy(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """合并 x,y 梯度"""
    sx = sobel(img, 1, 0, ksize)
    sy = sobel(img, 0, 1, ksize)
    return cv2.addWeighted(sx, 0.5, sy, 0.5, 0)


def laplacian(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize))


def scharr(img: np.ndarray, dx: int = 1, dy: int = 0) -> np.ndarray:
    """Scharr 比 Sobel 更精确（小 kernel 时）"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grad = cv2.Scharr(gray, cv2.CV_64F, dx, dy)
    return cv2.convertScaleAbs(grad)


def gradient_magnitude(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """梯度模长 √(Gx² + Gy²)，用于显著性"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    mag = np.sqrt(gx * gx + gy * gy)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
