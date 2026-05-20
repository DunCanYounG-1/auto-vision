"""algo/cv_classical/caliper.py — 卡尺工具 + 亚像素边缘 (工业测量核心).

- subpixel_edge_1d: 沿一条扫描线找亚像素边缘（抛物线拟合峰值）
- caliper_width: 测两条边缘间距（卡尺）
- edge_pairs: 沿矩形 ROI 多条扫描线测平均宽度
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray


@dataclass
class EdgePoint:
    pos: float        # 沿扫描线的亚像素位置
    strength: float   # 梯度强度
    polarity: int     # +1 暗→亮, -1 亮→暗


def _sample_line(gray: np.ndarray, p1: Tuple[float, float],
                 p2: Tuple[float, float], n: int) -> Tuple[np.ndarray, np.ndarray]:
    """沿 p1→p2 等距采样灰度. 返回 (values, coords)"""
    h, w = gray.shape[:2]
    # codex 加固：越界点 clip 到边界内，避免 remap 异常
    xs = np.clip(np.linspace(p1[0], p2[0], n), 0, w - 1)
    ys = np.clip(np.linspace(p1[1], p2[1], n), 0, h - 1)
    coords = np.stack([xs, ys], axis=1)
    vals = cv2.remap(gray, xs.astype(np.float32).reshape(-1, 1),
                     ys.astype(np.float32).reshape(-1, 1),
                     cv2.INTER_LINEAR).flatten()
    return vals, coords


def subpixel_edge_1d(values: np.ndarray, threshold: float = 10.0,
                     polarity: int = 0) -> List[EdgePoint]:
    """1D 信号上找亚像素边缘（梯度峰值 + 抛物线插值）.
    polarity: 0 任意 / +1 暗到亮 / -1 亮到暗
    """
    grad = np.gradient(values.astype(np.float32))
    edges = []
    for i in range(1, len(grad) - 1):
        g = grad[i]
        if abs(g) < threshold:
            continue
        # 局部极值
        if abs(g) >= abs(grad[i - 1]) and abs(g) >= abs(grad[i + 1]):
            pol = 1 if g > 0 else -1
            if polarity != 0 and pol != polarity:
                continue
            # 抛物线插值峰值位置
            denom = (grad[i - 1] - 2 * grad[i] + grad[i + 1])
            offset = 0.5 * (grad[i - 1] - grad[i + 1]) / denom if abs(denom) > 1e-6 else 0
            edges.append(EdgePoint(pos=i + offset, strength=abs(g), polarity=pol))
    return edges


def caliper_width(img: np.ndarray,
                  p1: Tuple[float, float], p2: Tuple[float, float],
                  n_samples: int = 200, threshold: float = 10.0) -> Optional[dict]:
    """卡尺：沿 p1→p2 扫描，测第一对边缘间距（亚像素）.

    Returns: {width_px, edge1, edge2, edges_all}
    """
    gray = to_gray(validate_image(img)).astype(np.float32)
    vals, coords = _sample_line(gray, p1, p2, n_samples)
    edges = subpixel_edge_1d(vals, threshold)
    if len(edges) < 2:
        return None
    # 取强度最高的两个
    edges_sorted = sorted(edges, key=lambda e: -e.strength)[:2]
    edges_sorted.sort(key=lambda e: e.pos)
    e1, e2 = edges_sorted
    line_len = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
    width_px = (e2.pos - e1.pos) / n_samples * line_len
    return {"width_px": float(width_px), "edge1": e1.pos, "edge2": e2.pos,
            "n_edges": len(edges)}


def caliper_rect_width(img: np.ndarray, cx: float, cy: float,
                       length: float, n_lines: int = 5,
                       angle_deg: float = 0.0, threshold: float = 10.0) -> Optional[dict]:
    """矩形卡尺：多条平行扫描线测平均宽度（更鲁棒）.
    扫描线垂直于 angle_deg 方向，跨度 length，居中于 (cx,cy).
    """
    widths = []
    rad = np.radians(angle_deg)
    # 扫描方向（测量方向）
    dx, dy = np.cos(rad), np.sin(rad)
    # 平行偏移方向（垂直）
    px, py = -dy, dx
    for i in range(n_lines):
        off = (i - n_lines // 2) * 5
        ocx, ocy = cx + px * off, cy + py * off
        p1 = (ocx - dx * length / 2, ocy - dy * length / 2)
        p2 = (ocx + dx * length / 2, ocy + dy * length / 2)
        r = caliper_width(img, p1, p2, threshold=threshold)
        if r:
            widths.append(r["width_px"])
    if not widths:
        return None
    return {"width_px_mean": float(np.mean(widths)),
            "width_px_std": float(np.std(widths)),
            "n_valid": len(widths)}
