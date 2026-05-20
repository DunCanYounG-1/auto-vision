"""algo/cv_classical/stitching.py — 图像拼接 + HDR + 三角测量 (codex R4 必补).

P1: cv2.Stitcher_create 全景拼接
P1: HDR / 曝光融合（Mertens / Debevec）
P1: triangulatePoints 三角测量（双目稀疏深度）
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, has_cv_feature, make_result, capability_gate


# ============ 全景拼接 (heavy, K230/MaixCAM gate) ============
@capability_gate("heavy_motion", heavy_imgsz=1280)
def stitch_panorama(images: List[np.ndarray], mode: str = "panorama") -> dict:
    """多图拼接全景.

    mode: 'panorama' or 'scans'（适合扫描类）
    """
    if not has_cv_feature("stitcher"):
        return make_result(False, error="cv2.Stitcher 不可用")
    images = [validate_image(im) for im in images]
    try:
        if hasattr(cv2, "Stitcher_create"):
            mode_enum = cv2.Stitcher_PANORAMA if mode == "panorama" else cv2.Stitcher_SCANS
            stitcher = cv2.Stitcher_create(mode_enum)
        else:
            stitcher = cv2.createStitcher()
        status, pano = stitcher.stitch(images)
        if status != cv2.Stitcher_OK:
            return make_result(False, error=f"stitch fail code={status}")
        return make_result(True, result=pano)
    except Exception as e:
        return make_result(False, error=f"stitch err: {e}")


# ============ HDR / 曝光融合 ============
def exposure_fuse_mertens(images: List[np.ndarray]) -> np.ndarray:
    """Mertens 曝光融合（无需相机响应曲线，最简单）.

    输入：不同曝光的同场景 LDR 图列表.
    输出：融合后图（uint8）.
    """
    imgs = [validate_image(im) for im in images]
    merge = cv2.createMergeMertens()
    fused = merge.process(imgs)
    fused = np.clip(fused * 255, 0, 255).astype(np.uint8)
    return fused


@capability_gate("heavy_motion", heavy_imgsz=1280)
def hdr_debevec(images: List[np.ndarray], exposure_times_s: List[float]) -> np.ndarray:
    """Debevec HDR（带相机响应曲线估计）."""
    imgs = [validate_image(im) for im in images]
    times = np.array(exposure_times_s, dtype=np.float32)
    cal = cv2.createCalibrateDebevec()
    response = cal.process(imgs, times.copy())
    merge = cv2.createMergeDebevec()
    hdr = merge.process(imgs, times.copy(), response)
    # 色调映射
    tone = cv2.createTonemapReinhard(1.5, 0, 0, 0)
    ldr = tone.process(hdr)
    return np.clip(ldr * 255, 0, 255).astype(np.uint8)


# ============ 三角测量 ============
def triangulate_points(P1: np.ndarray, P2: np.ndarray,
                        pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """已知左右投影矩阵 + 匹配 2D 点 → 3D 点 (N, 3).

    P1, P2: (3, 4) 投影矩阵（来自 stereoRectify 输出）
    pts1, pts2: (N, 2) 像素坐标
    """
    pts1 = np.asarray(pts1, dtype=np.float32).T   # (2, N)
    pts2 = np.asarray(pts2, dtype=np.float32).T
    pts4d = cv2.triangulatePoints(P1, P2, pts1, pts2)
    pts3d = pts4d[:3] / pts4d[3:4]                 # 齐次坐标归一
    return pts3d.T                                  # (N, 3)


# ============ 颜色校正 / 白平衡（codex R4 补）============
def gray_world_white_balance(img: np.ndarray) -> np.ndarray:
    """灰世界白平衡：假设场景平均色应为灰"""
    img = validate_image(img)
    mean_per_ch = img.mean(axis=(0, 1))
    gray = mean_per_ch.mean()
    gain = gray / np.clip(mean_per_ch, 1, None)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def simplest_color_balance(img: np.ndarray, satur_pct: float = 1.0) -> np.ndarray:
    """简单色彩平衡：每通道按百分位拉伸"""
    img = validate_image(img)
    out = np.zeros_like(img)
    for c in range(img.shape[2] if img.ndim == 3 else 1):
        ch = img[..., c] if img.ndim == 3 else img
        lo, hi = np.percentile(ch, [satur_pct, 100 - satur_pct])
        scaled = np.clip((ch.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255)
        if img.ndim == 3:
            out[..., c] = scaled
        else:
            out = scaled
    return out.astype(np.uint8)
