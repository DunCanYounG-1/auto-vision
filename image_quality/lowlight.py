#!/usr/bin/env python3
"""image_quality/lowlight.py — 低光增强（策略型，非模型型）.

codex 红线：R3 只做策略/参数建议，不承诺通用画质增强模型.

策略：
    1. 经典方法：Gamma + CLAHE + ISP 参数推荐（无外部模型，CPU 也能跑）
    2. 可选：Zero-DCE-lite 单模型（5MB，仅 RK3588+ / Jetson 启用）

用法：作为 pipeline 前处理插件
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("auto_vision.image_quality.lowlight")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# ============ 经典方法：Gamma + CLAHE ============
def gamma_correct(img: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """Gamma 校正"""
    inv = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, lut) if HAS_CV2 else img


def clahe(img: np.ndarray, clip_limit: float = 3.0, tile_grid: tuple = (8, 8)) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization"""
    if not HAS_CV2:
        return img
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    c = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    yuv[..., 0] = c.apply(yuv[..., 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def enhance_classical(img: np.ndarray, gamma: float = 1.5, clahe_clip: float = 3.0) -> np.ndarray:
    """经典低光增强 = gamma + CLAHE。30 行 OpenCV，无外部模型"""
    return clahe(gamma_correct(img, gamma), clahe_clip)


# ============ 可选：Zero-DCE-lite（仅高算力平台）============
class ZeroDCELite:
    """Zero-DCE-lite 单模型推理（按 platform 加载 onnx/rknn/engine）"""

    PLATFORM_SUPPORTED = ("rk3588", "jetson_orin_nano_super", "maixcam2")

    def __init__(self, platform: str, model_path: Optional[str] = None):
        self.platform = platform
        if platform not in self.PLATFORM_SUPPORTED:
            raise ValueError(f"Zero-DCE only on {self.PLATFORM_SUPPORTED}, not {platform}")
        self.model_path = model_path
        self._loaded = False
        if not model_path or not Path(model_path).exists():
            logger.warning(f"Zero-DCE model {model_path} not found; install via MaixHub or HF")

    def enhance(self, img: np.ndarray) -> np.ndarray:
        """LL → enhanced"""
        if not self._loaded:
            # 兜底：用经典方法
            return enhance_classical(img)
        # TODO: 实施 onnxruntime/rknn 推理
        return img


# ============ 一键入口 ============
def auto_enhance(img: np.ndarray, scene: str = "auto", platform: str = "rk3588") -> np.ndarray:
    """根据场景自动选择策略"""
    if scene == "off":
        return img
    if scene in ("classical", "auto"):
        # 默认走经典 → 几乎无开销
        return enhance_classical(img)
    if scene == "model" and platform in ZeroDCELite.PLATFORM_SUPPORTED:
        try:
            return ZeroDCELite(platform).enhance(img)
        except Exception as e:
            logger.warning(f"Zero-DCE failed ({e}); fallback to classical")
            return enhance_classical(img)
    return enhance_classical(img)
