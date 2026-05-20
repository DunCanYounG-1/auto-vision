"""algo/cv_classical/shapes.py — 形状识别与分类 (竞赛高频).

- classify_shape: approxPolyDP 顶点数 → 三角/矩形/正方形/五边形/圆
- find_rectangles / find_triangles / find_circles_blob
- detect_concentric_circles: 同心圆（E 题靶）
- detect_cross: 十字定位
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray


@dataclass
class Shape:
    name: str               # triangle/square/rectangle/pentagon/circle/polygon
    contour: np.ndarray
    cx: float
    cy: float
    area: float
    vertices: int


def classify_shape(contour: np.ndarray) -> str:
    """按近似多边形顶点数 + 长宽比分类"""
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
    v = len(approx)
    if v == 3:
        return "triangle"
    if v == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ar = w / float(h)
        return "square" if 0.92 <= ar <= 1.08 else "rectangle"
    if v == 5:
        return "pentagon"
    # 圆形度判定
    area = cv2.contourArea(contour)
    circularity = 4 * np.pi * area / max(peri * peri, 1e-6)
    if circularity > 0.8:
        return "circle"
    return "polygon"


def find_shapes(img: np.ndarray, min_area: float = 200,
                use_otsu: bool = True) -> List[Shape]:
    """二值化后找所有形状并分类"""
    gray = to_gray(validate_image(img))
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if use_otsu:
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, th = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        M = cv2.moments(c)
        cx = M["m10"] / M["m00"] if M["m00"] else 0
        cy = M["m01"] / M["m00"] if M["m00"] else 0
        name = classify_shape(c)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        shapes.append(Shape(name=name, contour=c, cx=cx, cy=cy,
                           area=area, vertices=len(approx)))
    return shapes


def find_rectangles(img: np.ndarray, **kw) -> List[Shape]:
    return [s for s in find_shapes(img, **kw) if s.name in ("square", "rectangle")]


def find_triangles(img: np.ndarray, **kw) -> List[Shape]:
    return [s for s in find_shapes(img, **kw) if s.name == "triangle"]


def find_circles_hough(img: np.ndarray, dp: float = 1.2, min_dist: int = 20,
                       param1: int = 100, param2: int = 30,
                       min_radius: int = 0, max_radius: int = 0) -> np.ndarray:
    """返回 (x, y, r) array"""
    gray = to_gray(validate_image(img))
    blur = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp, min_dist,
                               param1=param1, param2=param2,
                               minRadius=min_radius, maxRadius=max_radius)
    return circles[0] if circles is not None else np.zeros((0, 3))


# ============ 同心圆（E 题靶心）============
def detect_concentric_circles(img: np.ndarray,
                              center_tol: int = 15) -> Optional[dict]:
    """检测同心圆，返回靶心 + 各半径.

    Returns: {"center": (cx, cy), "radii": [r1, r2,...], "n_rings": N}
    """
    circles = find_circles_hough(img, min_dist=10, param2=25)
    if len(circles) < 2:
        return None
    # 按圆心聚类（同心 = 圆心接近）
    cx_mean = np.mean(circles[:, 0])
    cy_mean = np.mean(circles[:, 1])
    concentric = [c for c in circles
                  if abs(c[0] - cx_mean) < center_tol and abs(c[1] - cy_mean) < center_tol]
    if len(concentric) < 2:
        return None
    radii = sorted([float(c[2]) for c in concentric])
    return {"center": (float(cx_mean), float(cy_mean)),
            "radii": radii, "n_rings": len(radii)}


# ============ 十字定位 ============
def detect_cross(img: np.ndarray, line_threshold: int = 80) -> Optional[Tuple[float, float]]:
    """检测十字线交点（两条近垂直直线的交点）"""
    gray = to_gray(validate_image(img))
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, line_threshold)
    if lines is None or len(lines) < 2:
        return None
    # 分成水平 / 垂直两组
    horiz, vert = [], []
    for rho, theta in lines[:, 0]:
        if abs(theta - np.pi / 2) < np.pi / 6:      # ~90°水平线
            horiz.append((rho, theta))
        elif theta < np.pi / 6 or theta > 5 * np.pi / 6:   # ~0°垂直线
            vert.append((rho, theta))
    if not horiz or not vert:
        return None
    # 取各组第一条求交点
    r1, t1 = horiz[0]; r2, t2 = vert[0]
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    b = np.array([r1, r2])
    try:
        x, y = np.linalg.solve(A, b)
        return (float(x), float(y))
    except np.linalg.LinAlgError:
        return None


def draw_shapes(img: np.ndarray, shapes: List[Shape]) -> np.ndarray:
    out = img.copy()
    for s in shapes:
        cv2.drawContours(out, [s.contour], -1, (0, 255, 0), 2)
        cv2.putText(out, s.name, (int(s.cx) - 20, int(s.cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out
