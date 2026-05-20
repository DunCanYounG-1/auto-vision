"""algo/cv_classical/meter.py — 仪表读数 (七段数码管 + 指针式).

- seven_segment_digit: 单个七段数字识别（纯 OpenCV，无需模型）
- read_seven_segment: 多位数码管读数
- pointer_meter_angle: 指针式仪表指针角度 → 读数
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray, make_result


# 七段编码: (top, tl, tr, mid, bl, br, bottom) → digit
SEVEN_SEG_LUT = {
    (1, 1, 1, 0, 1, 1, 1): 0,
    (0, 0, 1, 0, 0, 1, 0): 1,
    (1, 0, 1, 1, 1, 0, 1): 2,
    (1, 0, 1, 1, 0, 1, 1): 3,
    (0, 1, 1, 1, 0, 1, 0): 4,
    (1, 1, 0, 1, 0, 1, 1): 5,
    (1, 1, 0, 1, 1, 1, 1): 6,
    (1, 0, 1, 0, 0, 1, 0): 7,
    (1, 1, 1, 1, 1, 1, 1): 8,
    (1, 1, 1, 1, 0, 1, 1): 9,
}


def seven_segment_digit(roi: np.ndarray, on_ratio: float = 0.5) -> Optional[int]:
    """识别单个七段数字 ROI（已裁好、二值化前的灰度/彩色）."""
    gray = to_gray(validate_image(roi))
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 若亮段是暗的则反相
    if th.mean() > 127:
        th = cv2.bitwise_not(th)
    h, w = th.shape
    # 七段区域（相对比例）
    segs = {
        "top":    (0.15, 0.0, 0.85, 0.15),
        "tl":     (0.0, 0.1, 0.2, 0.5),
        "tr":     (0.8, 0.1, 1.0, 0.5),
        "mid":    (0.15, 0.42, 0.85, 0.58),
        "bl":     (0.0, 0.5, 0.2, 0.9),
        "br":     (0.8, 0.5, 1.0, 0.9),
        "bottom": (0.15, 0.85, 0.85, 1.0),
    }
    order = ["top", "tl", "tr", "mid", "bl", "br", "bottom"]
    state = []
    for s in order:
        x1, y1, x2, y2 = segs[s]
        seg = th[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
        on = 1 if seg.size > 0 and (cv2.countNonZero(seg) / seg.size) > on_ratio else 0
        state.append(on)
    return SEVEN_SEG_LUT.get(tuple(state))


def read_seven_segment(img: np.ndarray, min_digit_w: int = 8,
                       min_digit_h: int = 20) -> dict:
    """多位数码管读数（自动分割数字）."""
    gray = to_gray(validate_image(img))
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() > 127:
        th = cv2.bitwise_not(th)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    digit_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= min_digit_w and h >= min_digit_h:
            digit_boxes.append((x, y, w, h))
    digit_boxes.sort(key=lambda b: b[0])      # 左到右
    digits = []
    for x, y, w, h in digit_boxes:
        d = seven_segment_digit(img[y:y + h, x:x + w])
        digits.append(d if d is not None else "?")
    value_str = "".join(str(d) for d in digits)
    return make_result(bool(digits), result=value_str, digits=digits,
                       boxes=digit_boxes)


# ============ 指针式仪表 ============
def pointer_meter_angle(img: np.ndarray, center: Optional[Tuple[int, int]] = None,
                        min_line_length: int = 30) -> Optional[dict]:
    """指针式仪表：找最长直线（指针）→ 角度.

    Returns: {angle_deg, pointer_line, center}
    angle_deg: 0°=正右(3点钟)，逆时针正
    """
    gray = to_gray(validate_image(img))
    h, w = gray.shape
    if center is None:
        center = (w // 2, h // 2)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50,
                            minLineLength=min_line_length, maxLineGap=10)
    if lines is None:
        return None
    # 找离中心最近且最长的线（指针）
    best, best_len = None, 0
    cx, cy = center
    for x1, y1, x2, y2 in lines[:, 0]:
        # 端点离中心距离
        d1 = np.hypot(x1 - cx, y1 - cy)
        d2 = np.hypot(x2 - cx, y2 - cy)
        length = np.hypot(x2 - x1, y2 - y1)
        # 一端靠近中心
        if min(d1, d2) < max(h, w) * 0.2 and length > best_len:
            best, best_len = (x1, y1, x2, y2), length
    if best is None:
        return None
    x1, y1, x2, y2 = best
    # 指针远端
    far = (x1, y1) if np.hypot(x1 - cx, y1 - cy) > np.hypot(x2 - cx, y2 - cy) else (x2, y2)
    angle = np.degrees(np.arctan2(-(far[1] - cy), far[0] - cx))   # 屏幕 y 向下
    return {"angle_deg": float(angle), "pointer_line": best, "center": center}


def pointer_value(angle_deg: float, angle_min: float, angle_max: float,
                  value_min: float, value_max: float) -> float:
    """指针角度 → 读数（线性刻度）."""
    # 归一
    span = angle_max - angle_min
    t = (angle_deg - angle_min) / span if span else 0
    return value_min + t * (value_max - value_min)
