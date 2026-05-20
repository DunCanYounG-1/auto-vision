"""algo/cv_classical/defect.py — 缺陷检测 (工业).

- template_diff: 模板差分（absdiff + threshold）找异常区
- surface_scratch: 表面划痕（梯度 + 形态学）
- blob_anomaly: 连通域异常（面积/形状离群）
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, to_gray, make_result
from . import registration as _reg


def template_diff(template: np.ndarray, target: np.ndarray,
                  align: bool = True, diff_threshold: int = 40,
                  min_defect_area: int = 20) -> dict:
    """模板差分缺陷检测.

    Args:
        align: True 时先用 ECC 配准（消除位移）
        diff_threshold: 差异二值化阈值
    Returns: {ok, result:[(x,y,w,h,area)...], diff_mask, n_defects}
    """
    t = to_gray(validate_image(template))
    x = to_gray(validate_image(target))
    if t.shape != x.shape:
        x = cv2.resize(x, (t.shape[1], t.shape[0]))

    if align:
        r = _reg.register_ecc(t, x, motion_type="translation")
        if r["ok"] and r.get("warped") is not None:
            x = to_gray(r["warped"]) if r["warped"].ndim == 3 else r["warped"]

    diff = cv2.absdiff(t, x)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, mask = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    defects = []
    for c in contours:
        a = cv2.contourArea(c)
        if a < min_defect_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        defects.append((bx, by, bw, bh, int(a)))
    return make_result(bool(defects), result=defects, diff_mask=mask,
                       n_defects=len(defects))


def surface_scratch(img: np.ndarray, sensitivity: int = 30,
                    min_length: int = 30) -> dict:
    """表面划痕：方向梯度 + 形态学拉长结构"""
    gray = to_gray(validate_image(img))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # 黑帽突出暗划痕 / 顶帽突出亮划痕
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    combined = cv2.add(blackhat, tophat)
    _, mask = cv2.threshold(combined, sensitivity, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scratches = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) >= min_length:
            scratches.append((x, y, w, h))
    return make_result(bool(scratches), result=scratches, mask=mask,
                       n_scratches=len(scratches))


def blob_anomaly(img: np.ndarray, expected_area: float,
                 area_tolerance: float = 0.3) -> dict:
    """连通域面积离群检测（多/少料、尺寸异常）"""
    gray = to_gray(validate_image(img))
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    anomalies = []
    lo, hi = expected_area * (1 - area_tolerance), expected_area * (1 + area_tolerance)
    for c in contours:
        a = cv2.contourArea(c)
        if a < 10:
            continue
        if not (lo <= a <= hi):
            x, y, w, h = cv2.boundingRect(c)
            anomalies.append((x, y, w, h, int(a)))
    return make_result(bool(anomalies), result=anomalies, n_anomalies=len(anomalies))
