"""algo/cv_classical/geometry.py — 几何变换（含逆透视 IPM）.

★ 用户特别要求：必须有"逆透视"

提供:
    - IPM (Inverse Perspective Mapping) 鸟瞰图变换
    - homography 单应估计 (RANSAC)
    - affine / perspective warp
    - rotation / scaling / translation
    - undistort 镜头去畸变（需配合 calibration.py）
    - PnP 位姿估计
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


# ============ ★ IPM 逆透视（最重要） ============
def ipm_bird_eye(
    image: np.ndarray,
    src_pts: np.ndarray,
    dst_size: Tuple[int, int] = (640, 480),
    dst_pts: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """逆透视映射（鸟瞰图）.

    Args:
        image: BGR ndarray
        src_pts: 4 个源图像点 [(x,y),...] 通常是地面上的梯形 4 角
        dst_size: (W, H) 鸟瞰图大小
        dst_pts: 4 个目标点；为 None 时默认是 dst_size 的矩形 4 角

    Returns:
        (bird_eye_img, M)  M 是 3×3 透视变换矩阵

    典型场景：车道线检测 / 停车位 / 地面纹理分析
    """
    if dst_pts is None:
        w, h = dst_size
        dst_pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    src_pts = np.asarray(src_pts, dtype=np.float32).reshape(4, 2)
    dst_pts = np.asarray(dst_pts, dtype=np.float32).reshape(4, 2)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    bird = cv2.warpPerspective(image, M, dst_size,
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT)
    return bird, M


def inverse_ipm(bird_eye_img: np.ndarray, M: np.ndarray,
                output_size: Tuple[int, int]) -> np.ndarray:
    """从鸟瞰图反推回原始视角"""
    Minv = np.linalg.inv(M)
    return cv2.warpPerspective(bird_eye_img, Minv, output_size,
                                flags=cv2.INTER_LINEAR)


def ipm_default_road_quad(image_shape: Tuple[int, int],
                            top_y_ratio: float = 0.6,
                            top_x_ratio: float = 0.4) -> np.ndarray:
    """车道场景默认梯形 ROI（启发式）.

    image_shape = (H, W)
    top_y_ratio: 梯形上边距离图顶的比例 (0.6 = 上边在中下)
    top_x_ratio: 上边宽度占总宽度的比例
    """
    H, W = image_shape[:2]
    top_y = int(H * top_y_ratio)
    half_top_w = int(W * top_x_ratio / 2)
    return np.array([
        [W // 2 - half_top_w, top_y],          # top-left
        [W // 2 + half_top_w, top_y],          # top-right
        [W,                   H],              # bottom-right
        [0,                   H],              # bottom-left
    ], dtype=np.float32)


# ============ 单应估计 / RANSAC ============
def estimate_homography(src_pts: np.ndarray, dst_pts: np.ndarray,
                          method: int = cv2.RANSAC,
                          ransac_thresh: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    """估计 H 矩阵（来自匹配点对）."""
    H, mask = cv2.findHomography(src_pts, dst_pts, method, ransac_thresh)
    return H, mask


def warp_with_H(image: np.ndarray, H: np.ndarray,
                  output_size: Tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(image, H, output_size, flags=cv2.INTER_LINEAR)


# ============ 仿射变换 ============
def rotate(image: np.ndarray, angle: float, scale: float = 1.0,
            center: Optional[Tuple[float, float]] = None) -> np.ndarray:
    h, w = image.shape[:2]
    if center is None:
        center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)


def resize_aspect(image: np.ndarray, max_side: int = 640) -> np.ndarray:
    """保持长宽比 resize"""
    h, w = image.shape[:2]
    r = max_side / max(h, w)
    return cv2.resize(image, (int(w * r), int(h * r)))


def affine_3pts(image: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """3 对点构造仿射矩阵并 warp"""
    M = cv2.getAffineTransform(src_pts.astype(np.float32), dst_pts.astype(np.float32))
    h, w = image.shape[:2]
    return cv2.warpAffine(image, M, (w, h))


# ============ PnP 位姿估计 ============
def solve_pnp(object_pts: np.ndarray, image_pts: np.ndarray,
                camera_matrix: np.ndarray, dist_coeffs: np.ndarray,
                method: int = cv2.SOLVEPNP_ITERATIVE) -> Tuple[np.ndarray, np.ndarray]:
    """已知物点 3D + 像素 2D + 内参 → 求 rvec, tvec.
    用于 ArUco 标定 / AR / 工件定位.
    """
    ok, rvec, tvec = cv2.solvePnP(object_pts, image_pts,
                                    camera_matrix, dist_coeffs, flags=method)
    return rvec, tvec


def project_points(object_pts: np.ndarray, rvec: np.ndarray, tvec: np.ndarray,
                     camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    """3D → 2D 重投影"""
    pts2d, _ = cv2.projectPoints(object_pts, rvec, tvec, camera_matrix, dist_coeffs)
    return pts2d.reshape(-1, 2)


# ============ 文档矫正（IPM 的特例）============
def document_scanner(image: np.ndarray, page_corners: np.ndarray,
                       output_size: Tuple[int, int] = (800, 1131)) -> np.ndarray:
    """4 角点矫正成 A4 比例（1131:800 ≈ √2:1）"""
    bird, _ = ipm_bird_eye(image, page_corners, output_size)
    return bird


def auto_document_scanner(image: np.ndarray) -> Optional[np.ndarray]:
    """自动找最大四边形并矫正（适用于纸张/卡片在简单背景）"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 75, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return document_scanner(image, approx.reshape(4, 2))
    return None
