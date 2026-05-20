"""algo/cv_classical/pyramid.py — 多尺度金字塔 (codex R4 必补).

P0: pyrDown / pyrUp / build_pyramid / buildOpticalFlowPyramid
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from ._utils import validate_image


def pyr_down(img: np.ndarray) -> np.ndarray:
    """1/2 下采样（Gauss 平滑 + 抽取）"""
    return cv2.pyrDown(validate_image(img))


def pyr_up(img: np.ndarray) -> np.ndarray:
    """2× 上采样（插值 + Gauss）"""
    return cv2.pyrUp(validate_image(img))


def build_pyramid(img: np.ndarray, levels: int = 4) -> List[np.ndarray]:
    """构建 Gauss 金字塔，第 0 层是原图，第 i 层是 1/2^i"""
    img = validate_image(img)
    pyr = [img]
    for _ in range(levels - 1):
        if min(pyr[-1].shape[:2]) < 2:
            break
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def laplacian_pyramid(img: np.ndarray, levels: int = 4) -> List[np.ndarray]:
    """Laplacian 金字塔（每层 = 原层 - pyrUp(下一层)），用于图像融合"""
    g = build_pyramid(img, levels)
    L = []
    for i in range(len(g) - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        L.append(cv2.subtract(g[i], up))
    L.append(g[-1])
    return L


def build_optical_flow_pyramid(img: np.ndarray, win_size: Tuple[int, int] = (21, 21),
                                 max_level: int = 3) -> List[np.ndarray]:
    """为 calcOpticalFlowPyrLK 预构建金字塔，多帧复用"""
    img = validate_image(img)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, pyr = cv2.buildOpticalFlowPyramid(gray, win_size, max_level)
    return pyr


def reconstruct_from_laplacian(L: List[np.ndarray]) -> np.ndarray:
    """从 Laplacian 金字塔重建图像"""
    img = L[-1]
    for i in range(len(L) - 2, -1, -1):
        img = cv2.pyrUp(img, dstsize=(L[i].shape[1], L[i].shape[0]))
        img = cv2.add(img, L[i])
    return img
