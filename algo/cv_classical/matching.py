"""algo/cv_classical/matching.py — 匹配 (template / BF / FLANN / RANSAC).

P0: 模板匹配 + BF/FLANN 描述符匹配
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


# ============ 模板匹配 ============
def template_match(image: np.ndarray, template: np.ndarray,
                     method: int = cv2.TM_CCOEFF_NORMED) -> Tuple[float, Tuple[int, int]]:
    """返回 (best_score, (x, y))"""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if template.ndim == 3:
        template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    result = cv2.matchTemplate(image, template, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    if method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        return min_val, min_loc
    return max_val, max_loc


def template_match_multi(image: np.ndarray, template: np.ndarray,
                           threshold: float = 0.8) -> List[Tuple[int, int]]:
    """多目标模板匹配 (NMS 简化版)"""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if template.ndim == 3:
        template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    locs = np.where(result >= threshold)
    return list(zip(locs[1].tolist(), locs[0].tolist()))


# ============ 描述符匹配 ============
def bf_match(desc1: np.ndarray, desc2: np.ndarray, cross_check: bool = True,
               norm_type: int = cv2.NORM_HAMMING) -> List:
    """Brute-force 匹配（ORB/BRISK 用 HAMMING，SIFT 用 L2）"""
    bf = cv2.BFMatcher(norm_type, crossCheck=cross_check)
    matches = bf.match(desc1, desc2)
    return sorted(matches, key=lambda m: m.distance)


def knn_match_ratio(desc1: np.ndarray, desc2: np.ndarray,
                      ratio: float = 0.75, norm_type: int = cv2.NORM_HAMMING) -> List:
    """Lowe's ratio test"""
    bf = cv2.BFMatcher(norm_type)
    matches = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in matches:
        if len(pair) < 2: continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def flann_match(desc1: np.ndarray, desc2: np.ndarray,
                  algorithm: int = 6,    # FLANN_INDEX_LSH
                  table_number: int = 12, key_size: int = 20,
                  multi_probe_level: int = 2) -> List:
    """FLANN 适合大量描述符（ORB 用 LSH）"""
    index_params = dict(algorithm=algorithm, table_number=table_number,
                         key_size=key_size, multi_probe_level=multi_probe_level)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    return flann.match(desc1, desc2)


def draw_matches(img1, kp1, img2, kp2, matches, max_draw: int = 30) -> np.ndarray:
    return cv2.drawMatches(img1, kp1, img2, kp2, matches[:max_draw], None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


# ============ RANSAC 配合单应估计 ============
def ransac_homography(kp1, kp2, matches, ransac_thresh: float = 5.0):
    """从匹配点计算 H. 复用 geometry.estimate_homography 的 RANSAC"""
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    return H, mask
