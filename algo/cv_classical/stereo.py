"""algo/cv_classical/stereo.py — 立体视觉.

平台 capability: K230/MaixCAM 关闭（无内存跑 SGBM）.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from ._utils import capability_gate, validate_image


# ============ StereoBM (块匹配，最快) ============
class StereoBM:
    def __init__(self, num_disparities: int = 64, block_size: int = 15):
        # num_disparities 必须 16 的倍数
        self.bm = cv2.StereoBM_create(num_disparities, block_size)

    def compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        gl = left if left.ndim == 2 else cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = right if right.ndim == 2 else cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        return self.bm.compute(gl, gr)


@capability_gate("stereo", heavy_imgsz=720)
def stereo_bm_disparity(left, right, num_disparities: int = 64, block_size: int = 15):
    """函数式 SGBM 包装（带 capability gate；推荐入口）"""
    return StereoBM(num_disparities, block_size).compute(left, right)


# ============ StereoSGBM (半全局，精度高) ============
class StereoSGBM:
    def __init__(self, min_disparity: int = 0, num_disparities: int = 96,
                  block_size: int = 5):
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * 3 * block_size ** 2,
            P2=32 * 3 * block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        gl = left if left.ndim == 2 else cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = right if right.ndim == 2 else cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        return self.sgbm.compute(gl, gr)


@capability_gate("stereo", heavy_imgsz=720,
                  fallback=lambda l, r, **kw: stereo_bm_disparity(l, r))
def stereo_sgbm_disparity(left, right, min_disparity: int = 0,
                            num_disparities: int = 96, block_size: int = 5):
    """函数式 SGBM 包装；K230/MaixCAM 自动退到 BM"""
    return StereoSGBM(min_disparity, num_disparities, block_size).compute(left, right)


# ============ 视差 → 深度 ============
def disparity_to_depth(disparity: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Q 来自 cv2.stereoRectify"""
    return cv2.reprojectImageTo3D(disparity, Q)


def disparity_to_depth_simple(disparity: np.ndarray, focal_length: float,
                                baseline_m: float) -> np.ndarray:
    """简化：Z = f*B/d，单位 m"""
    d = disparity.astype(np.float32) / 16.0   # SGBM 返回 16x 的视差
    d[d <= 0] = 0.0001
    return focal_length * baseline_m / d


# ============ Rectify（结合 calibration.stereo_calibrate 输出）============
def rectify_pair(left: np.ndarray, right: np.ndarray,
                   K1, D1, K2, D2, R, T) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对齐左右图（行对齐），用于 SGBM 输入"""
    h, w = left.shape[:2]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (w, h), R, T)
    map1l, map2l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (w, h), cv2.CV_16SC2)
    map1r, map2r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (w, h), cv2.CV_16SC2)
    lr = cv2.remap(left, map1l, map2l, cv2.INTER_LINEAR)
    rr = cv2.remap(right, map1r, map2r, cv2.INTER_LINEAR)
    return lr, rr, Q
