"""algo/cv_classical/quality.py — 图像质量评估 (IQA).

P0: Laplacian variance（清晰度/blur 检测，最便宜）
P1: BRISQUE（无参考，cv2.quality 模块）
P2: NIQE（无参考，独立 repo）
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


# ============ Laplacian variance — Blur 检测 ============
def laplacian_variance(image: np.ndarray) -> float:
    """方差越大越清晰。<100 通常认为模糊"""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_blurry(image: np.ndarray, threshold: float = 100.0) -> bool:
    return laplacian_variance(image) < threshold


# ============ BRISQUE (cv2.quality 模块) ============
def brisque_score(image: np.ndarray,
                    model_path: Optional[str] = None,
                    range_path: Optional[str] = None) -> Optional[float]:
    """BRISQUE 0-100，越小越好.
    OpenCV 主线不带 model；要下载 https://github.com/opencv/opencv_contrib/tree/master/modules/quality/samples
    """
    try:
        q = cv2.quality.QualityBRISQUE_create(
            model_file_path=model_path or "brisque_model_live.yml",
            range_file_path=range_path or "brisque_range_live.yml",
        )
        score = q.compute(image)
        return float(score[0])
    except Exception:
        return None


# ============ 亮度 / 对比度统计 ============
def brightness(image: np.ndarray) -> float:
    """平均亮度 (Y 通道)"""
    if image.ndim == 2:
        return float(image.mean())
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
    return float(yuv[..., 0].mean())


def contrast(image: np.ndarray) -> float:
    """Michelson 对比度近似（max-min/max+min）"""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mx, mn = float(gray.max()), float(gray.min())
    return (mx - mn) / (mx + mn + 1e-6)


def saturation(image: np.ndarray) -> float:
    """平均饱和度 (HSV S 通道)"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return float(hsv[..., 1].mean())


def overexposed_ratio(image: np.ndarray, threshold: int = 240) -> float:
    """过曝像素占比"""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float((gray >= threshold).mean())


def underexposed_ratio(image: np.ndarray, threshold: int = 15) -> float:
    """欠曝像素占比"""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float((gray <= threshold).mean())


# ============ 综合质量评分 ============
def quality_report(image: np.ndarray) -> dict:
    """一次性返回所有指标"""
    return {
        "laplacian_variance": laplacian_variance(image),
        "is_blurry": is_blurry(image),
        "brightness": brightness(image),
        "contrast": contrast(image),
        "saturation": saturation(image),
        "overexposed_ratio": overexposed_ratio(image),
        "underexposed_ratio": underexposed_ratio(image),
    }
