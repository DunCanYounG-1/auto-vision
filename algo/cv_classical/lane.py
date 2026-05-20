"""algo/cv_classical/lane.py — 车道线检测 (IPM + Hough 经典组合).

★ 用户特别要求："逆透视" 等经典算法

完整流程：
    1. Undistort（如果有标定）
    2. 颜色空间提取（HLS L 通道 + LAB B 通道，对黄白车道线敏感）
    3. Sobel 梯度 + 阈值 → 二值图
    4. IPM 鸟瞰图
    5. 滑动窗口找峰值 / Hough 提取直线
    6. 二次多项式拟合
    7. 反投影回原图
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import geometry as _geom
from . import edges as _edges
from . import shape as _shape
from ._utils import capability_gate


@dataclass
class LaneResult:
    bird_eye: np.ndarray              # 鸟瞰图（用于调试）
    binary: np.ndarray                 # 二值化结果
    left_fit: Optional[np.ndarray] = None     # 二次多项式系数 [a, b, c]
    right_fit: Optional[np.ndarray] = None
    left_pts: Optional[np.ndarray] = None
    right_pts: Optional[np.ndarray] = None
    overlay: Optional[np.ndarray] = None       # 原图标注好的


# ============ 车道线颜色提取 ============
def color_threshold_lane(image: np.ndarray,
                            s_thresh: Tuple[int, int] = (170, 255),
                            l_thresh: Tuple[int, int] = (200, 255),
                            sx_thresh: Tuple[int, int] = (20, 100)) -> np.ndarray:
    """HLS S 通道（饱和度，对黄线）+ L 通道（亮度，对白线）+ Sobel x"""
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
    l = hls[..., 1]; s = hls[..., 2]
    # Sobel X on L
    sx = cv2.Sobel(l, cv2.CV_64F, 1, 0, ksize=3)
    sx_abs = np.absolute(sx)
    sx_scaled = np.uint8(255 * sx_abs / sx_abs.max())
    sxbinary = np.zeros_like(sx_scaled)
    sxbinary[(sx_scaled >= sx_thresh[0]) & (sx_scaled <= sx_thresh[1])] = 1
    # S 阈值
    sbin = np.zeros_like(s)
    sbin[(s >= s_thresh[0]) & (s <= s_thresh[1])] = 1
    # L 阈值（白线）
    lbin = np.zeros_like(l)
    lbin[(l >= l_thresh[0]) & (l <= l_thresh[1])] = 1
    combined = np.zeros_like(sxbinary)
    combined[(sbin == 1) | (sxbinary == 1) | (lbin == 1)] = 255
    return combined


# ============ 主管道 ============
@capability_gate("lane", heavy_imgsz=1280)
def detect_lane(image: np.ndarray,
                  ipm_src_quad: Optional[np.ndarray] = None,
                  bird_size: Tuple[int, int] = (720, 720)) -> LaneResult:
    """主入口：BGR 图 → LaneResult"""
    h, w = image.shape[:2]

    # 1. IPM 梯形 ROI
    if ipm_src_quad is None:
        ipm_src_quad = _geom.ipm_default_road_quad((h, w))

    # 2. 颜色阈值（在原图做）
    binary = color_threshold_lane(image)

    # 3. IPM 鸟瞰
    bird, M = _geom.ipm_bird_eye(binary, ipm_src_quad, bird_size)

    # 4. 滑动窗口找左右车道点
    left_pts, right_pts = sliding_window_search(bird)

    # 5. 二次拟合
    left_fit = np.polyfit(left_pts[:, 1], left_pts[:, 0], 2) if len(left_pts) > 50 else None
    right_fit = np.polyfit(right_pts[:, 1], right_pts[:, 0], 2) if len(right_pts) > 50 else None

    # 6. 反投影绘制
    overlay = draw_lane_overlay(image, bird, left_fit, right_fit, M, bird_size)

    return LaneResult(
        bird_eye=bird, binary=binary,
        left_fit=left_fit, right_fit=right_fit,
        left_pts=left_pts, right_pts=right_pts,
        overlay=overlay,
    )


# ============ 滑动窗口 ============
def sliding_window_search(binary_bird: np.ndarray,
                            n_windows: int = 9,
                            margin: int = 80,
                            min_pix: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """在鸟瞰二值图上分别找左右车道点"""
    H, W = binary_bird.shape
    histogram = np.sum(binary_bird[H // 2:], axis=0)
    midpoint = W // 2
    left_x = int(np.argmax(histogram[:midpoint]))
    right_x = int(np.argmax(histogram[midpoint:])) + midpoint

    window_h = H // n_windows
    nonzero = binary_bird.nonzero()
    nonzero_y = np.array(nonzero[0]); nonzero_x = np.array(nonzero[1])

    left_idx, right_idx = [], []
    for w in range(n_windows):
        y_low = H - (w + 1) * window_h
        y_high = H - w * window_h
        win_xl_lo = left_x - margin; win_xl_hi = left_x + margin
        win_xr_lo = right_x - margin; win_xr_hi = right_x + margin

        good_l = ((nonzero_y >= y_low) & (nonzero_y < y_high) &
                  (nonzero_x >= win_xl_lo) & (nonzero_x < win_xl_hi)).nonzero()[0]
        good_r = ((nonzero_y >= y_low) & (nonzero_y < y_high) &
                  (nonzero_x >= win_xr_lo) & (nonzero_x < win_xr_hi)).nonzero()[0]
        left_idx.append(good_l)
        right_idx.append(good_r)
        if len(good_l) > min_pix:
            left_x = int(np.mean(nonzero_x[good_l]))
        if len(good_r) > min_pix:
            right_x = int(np.mean(nonzero_x[good_r]))

    left_idx = np.concatenate(left_idx) if left_idx else np.array([], dtype=int)
    right_idx = np.concatenate(right_idx) if right_idx else np.array([], dtype=int)
    left_pts = np.column_stack([nonzero_x[left_idx], nonzero_y[left_idx]])
    right_pts = np.column_stack([nonzero_x[right_idx], nonzero_y[right_idx]])
    return left_pts, right_pts


# ============ 绘制 ============
def draw_lane_overlay(orig: np.ndarray, bird: np.ndarray,
                        left_fit, right_fit, M: np.ndarray,
                        bird_size: Tuple[int, int]) -> np.ndarray:
    H, W = orig.shape[:2]
    bird_overlay = np.zeros((bird_size[1], bird_size[0], 3), dtype=np.uint8)
    if left_fit is not None and right_fit is not None:
        ys = np.linspace(0, bird_size[1] - 1, bird_size[1])
        left_x = np.polyval(left_fit, ys)
        right_x = np.polyval(right_fit, ys)
        pts_l = np.array([np.transpose(np.vstack([left_x, ys]))])
        pts_r = np.array([np.flipud(np.transpose(np.vstack([right_x, ys])))])
        pts = np.hstack((pts_l, pts_r))
        cv2.fillPoly(bird_overlay, np.int_(pts), (0, 255, 0))
    Minv = np.linalg.inv(M)
    unwarp = cv2.warpPerspective(bird_overlay, Minv, (W, H))
    return cv2.addWeighted(orig, 1.0, unwarp, 0.4, 0)


# ============ Hough 直线版车道 (简化版，无 IPM) ============
def hough_lane_simple(image: np.ndarray, roi_top_ratio: float = 0.6) -> List[Tuple]:
    """不走 IPM 的最简化车道线检测，仅 Canny + HoughP，适合 K230 等低算力"""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    # ROI mask（梯形）
    mask = np.zeros_like(edges)
    poly = np.array([[
        (0, h), (w, h),
        (int(w * 0.55), int(h * roi_top_ratio)),
        (int(w * 0.45), int(h * roi_top_ratio)),
    ]], dtype=np.int32)
    cv2.fillPoly(mask, poly, 255)
    edges_roi = cv2.bitwise_and(edges, mask)
    lines = cv2.HoughLinesP(edges_roi, 1, np.pi / 180, 50,
                              minLineLength=40, maxLineGap=100)
    if lines is None:
        return []
    return [tuple(l[0]) for l in lines]
