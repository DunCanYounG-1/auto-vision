"""algo/cv_classical/registration.py — 图像配准 (codex R4 必补).

P1: findTransformECC（亚像素精度对齐）
P1: phaseCorrelate（傅里叶域平移估计，超快）
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray, capability_gate, make_result


@capability_gate("homography_estim")
def register_ecc(template: np.ndarray, target: np.ndarray,
                   motion_type: str = "affine",
                   max_iter: int = 200, epsilon: float = 1e-6) -> dict:
    """ECC 图像配准（亚像素精度）.

    motion_type: 'translation' / 'euclidean' / 'affine' / 'homography'
    返回: {ok, result(warp_matrix), cc(相关系数), warped}
    """
    MOTION_MAP = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
        "homography": cv2.MOTION_HOMOGRAPHY,
    }
    mt = MOTION_MAP.get(motion_type, cv2.MOTION_AFFINE)
    t = to_gray(validate_image(template))
    x = to_gray(validate_image(target))
    # 初始化 warp
    warp_matrix = np.eye(3 if mt == cv2.MOTION_HOMOGRAPHY else 2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, epsilon)
    try:
        cc, warp_matrix = cv2.findTransformECC(t, x, warp_matrix, mt, criteria)
    except cv2.error as e:
        return make_result(False, error=f"ECC fail: {e}")

    h, w = t.shape[:2]
    if mt == cv2.MOTION_HOMOGRAPHY:
        warped = cv2.warpPerspective(target, warp_matrix, (w, h),
                                       flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    else:
        warped = cv2.warpAffine(target, warp_matrix, (w, h),
                                 flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return make_result(True, result=warp_matrix, cc=float(cc), warped=warped)


def phase_correlate(img1: np.ndarray, img2: np.ndarray) -> Tuple[Tuple[float, float], float]:
    """傅里叶域平移估计（速度极快，但只能平移）.

    Returns: ((dx, dy), response)
    """
    g1 = to_gray(validate_image(img1)).astype(np.float32)
    g2 = to_gray(validate_image(img2)).astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(g1, g2)
    return (dx, dy), float(response)


def align_via_phase(template: np.ndarray, target: np.ndarray) -> np.ndarray:
    """用相位相关估计平移，然后 warpAffine 对齐"""
    (dx, dy), _ = phase_correlate(template, target)
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    h, w = template.shape[:2]
    return cv2.warpAffine(target, M, (w, h))
