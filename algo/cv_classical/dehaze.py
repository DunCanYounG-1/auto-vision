"""algo/cv_classical/dehaze.py — 去雾 (暗通道先验, 纯 OpenCV 无模型).

He et al. Dark Channel Prior — 经典去雾，CPU 可跑.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from ._utils import validate_image, capability_gate


def dark_channel(img: np.ndarray, patch: int = 15) -> np.ndarray:
    """暗通道：每像素邻域内 RGB 最小值"""
    b, g, r = cv2.split(img)
    dc = cv2.min(cv2.min(b, g), r)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(dc, kernel)


def estimate_atmosphere(img: np.ndarray, dc: np.ndarray, top_ratio: float = 0.001) -> np.ndarray:
    """估计大气光 A（暗通道最亮 0.1% 像素对应原图最亮）"""
    h, w = dc.shape
    n = max(int(h * w * top_ratio), 1)
    flat_dc = dc.ravel()
    idx = flat_dc.argsort()[-n:]
    flat_img = img.reshape(-1, 3)
    A = flat_img[idx].max(axis=0).astype(np.float32)
    return A


@capability_gate("heavy_motion", heavy_imgsz=1280)
def dehaze(img: np.ndarray, omega: float = 0.95, patch: int = 15,
           t0: float = 0.1, guided: bool = True) -> np.ndarray:
    """暗通道去雾.

    Args:
        omega: 去雾程度 (0-1, 越大越彻底但可能过饱和)
        t0: 透射率下限
        guided: 用引导滤波细化透射率（更自然）
    """
    img = validate_image(img, gray_ok=False).astype(np.float32)
    A = estimate_atmosphere(img, dark_channel(img.astype(np.uint8), patch))
    A = np.maximum(A, 1.0)

    # 透射率估计
    norm = img / A
    t = 1 - omega * dark_channel((norm * 255).astype(np.uint8), patch).astype(np.float32) / 255
    t = np.clip(t, t0, 1.0)

    if guided:
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        try:
            t = cv2.ximgproc.guidedFilter(gray, t.astype(np.float32), 40, 1e-3)
        except AttributeError:
            t = cv2.blur(t, (40, 40))      # contrib 没有时用均值滤波兜底
    t = np.clip(t, t0, 1.0)

    # 复原 J = (I - A) / t + A
    t3 = cv2.merge([t, t, t])
    J = (img - A) / t3 + A
    return np.clip(J, 0, 255).astype(np.uint8)
