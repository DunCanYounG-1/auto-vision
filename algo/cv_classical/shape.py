"""algo/cv_classical/shape.py — 形状检测 (Hough / 轮廓 / 连通域)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


# ============ Hough 直线 / 圆 ============
def hough_lines(edges: np.ndarray, rho: float = 1, theta: float = np.pi / 180,
                  threshold: int = 100) -> Optional[np.ndarray]:
    """标准 Hough，返回 (rho, theta) array"""
    return cv2.HoughLines(edges, rho, theta, threshold)


def hough_lines_p(edges: np.ndarray, rho: float = 1, theta: float = np.pi / 180,
                    threshold: int = 50, min_line_length: int = 50,
                    max_line_gap: int = 10) -> Optional[np.ndarray]:
    """概率 Hough，返回线段端点 (x1,y1,x2,y2)"""
    return cv2.HoughLinesP(edges, rho, theta, threshold,
                            minLineLength=min_line_length, maxLineGap=max_line_gap)


def hough_circles(img: np.ndarray, dp: float = 1.2, min_dist: int = 30,
                    param1: int = 100, param2: int = 30,
                    min_radius: int = 0, max_radius: int = 0) -> Optional[np.ndarray]:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    return cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp, min_dist,
                             param1=param1, param2=param2,
                             minRadius=min_radius, maxRadius=max_radius)


# ============ 轮廓 / 连通域 ============
def find_contours(binary: np.ndarray, mode: int = cv2.RETR_EXTERNAL,
                    method: int = cv2.CHAIN_APPROX_SIMPLE) -> List[np.ndarray]:
    """返回轮廓列表（外部轮廓优先）"""
    cnts, _ = cv2.findContours(binary, mode, method)
    return list(cnts)


def filter_contours_by_area(contours: List[np.ndarray],
                              min_area: float = 100, max_area: float = 1e9) -> List[np.ndarray]:
    return [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]


def contour_bbox(contour: np.ndarray) -> Tuple[int, int, int, int]:
    return cv2.boundingRect(contour)


def min_area_rect(contour: np.ndarray) -> Tuple:
    """返回最小外接旋转矩形 (中心, (w,h), angle)"""
    return cv2.minAreaRect(contour)


def fit_ellipse(contour: np.ndarray):
    return cv2.fitEllipse(contour) if len(contour) >= 5 else None


def approx_polygon(contour: np.ndarray, epsilon_ratio: float = 0.02) -> np.ndarray:
    """近似多边形（如 4 边形 → 文档矫正用）"""
    peri = cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, epsilon_ratio * peri, True)


# ============ 连通域 ============
def connected_components(binary: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (n_labels, labels, stats, centroids).
    stats[:, cv2.CC_STAT_AREA] 是面积，CC_STAT_LEFT/TOP/WIDTH/HEIGHT 是 bbox.
    """
    return cv2.connectedComponentsWithStats(binary, connectivity=8)


# ============ 凸包 ============
def convex_hull(contour: np.ndarray) -> np.ndarray:
    return cv2.convexHull(contour)


# ============ 拟合工具（grok 工业补全）============
def fit_line(points: np.ndarray) -> tuple:
    """最小二乘拟合直线，返回 (vx, vy, x0, y0)"""
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    return float(vx), float(vy), float(x0), float(y0)


def min_enclosing_circle(contour: np.ndarray) -> tuple:
    """最小外接圆，返回 ((cx, cy), r)"""
    (x, y), r = cv2.minEnclosingCircle(contour)
    return (float(x), float(y)), float(r)


def min_enclosing_triangle(contour: np.ndarray):
    """最小外接三角形"""
    area, tri = cv2.minEnclosingTriangle(contour)
    return area, tri
