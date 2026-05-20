"""algo/cv_classical/morphology.py — 形态学操作.

P0: erode / dilate / open / close / tophat / blackhat / gradient / skeleton / 距离变换
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _kernel(shape: int = cv2.MORPH_RECT, size: int = 3):
    return cv2.getStructuringElement(shape, (size, size))


def erode(img: np.ndarray, ksize: int = 3, iterations: int = 1) -> np.ndarray:
    return cv2.erode(img, _kernel(cv2.MORPH_RECT, ksize), iterations=iterations)


def dilate(img: np.ndarray, ksize: int = 3, iterations: int = 1) -> np.ndarray:
    return cv2.dilate(img, _kernel(cv2.MORPH_RECT, ksize), iterations=iterations)


def opening(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """去白噪点"""
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, _kernel(cv2.MORPH_RECT, ksize))


def closing(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """填小黑洞"""
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, _kernel(cv2.MORPH_RECT, ksize))


def morph_gradient(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """dilate - erode → 形态学梯度（边缘）"""
    return cv2.morphologyEx(img, cv2.MORPH_GRADIENT, _kernel(cv2.MORPH_RECT, ksize))


def tophat(img: np.ndarray, ksize: int = 9) -> np.ndarray:
    """img - opening → 亮区检测"""
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, _kernel(cv2.MORPH_RECT, ksize))


def blackhat(img: np.ndarray, ksize: int = 9) -> np.ndarray:
    """closing - img → 暗区检测"""
    return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, _kernel(cv2.MORPH_RECT, ksize))


def skeleton(binary: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """二值图骨架（细化）—— OpenCV 主线无函数，用迭代腐蚀实现"""
    img = binary.copy()
    skel = np.zeros(img.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(max_iter):
        eroded = cv2.erode(img, element)
        opened = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skel


def distance_transform(binary: np.ndarray) -> np.ndarray:
    """每个非零像素到最近 0 的距离"""
    return cv2.distanceTransform(binary, cv2.DIST_L2, 5)


def fill_holes(binary: np.ndarray) -> np.ndarray:
    """填充内部黑洞（floodFill 法）"""
    img = binary.copy()
    h, w = img.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    inv = cv2.bitwise_not(img)
    cv2.floodFill(inv, mask, (0, 0), 0)
    return cv2.bitwise_not(inv)
