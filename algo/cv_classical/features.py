"""algo/cv_classical/features.py — 特征点检测.

P0: Harris / FAST / ORB (默认免费)
P1: BRISK / AKAZE
P2: SIFT / SURF (opencv-contrib)
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


# ============ Harris 角点 ============
def harris_corners(img: np.ndarray, block_size: int = 2, ksize: int = 3,
                     k: float = 0.04, threshold_ratio: float = 0.01) -> np.ndarray:
    """返回角点位置 (N, 2) 像素坐标"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)
    dst = cv2.cornerHarris(gray, block_size, ksize, k)
    keypoints = np.argwhere(dst > threshold_ratio * dst.max())
    return keypoints[:, ::-1]   # (x, y)


def shi_tomasi(img: np.ndarray, max_corners: int = 100,
                 quality: float = 0.01, min_dist: int = 10) -> np.ndarray:
    """goodFeaturesToTrack — KLT 光流前置"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(gray, max_corners, quality, min_dist)
    return pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2))


def corner_sub_pix(img: np.ndarray, corners: np.ndarray,
                     win_size: tuple = (5, 5), zero_zone: tuple = (-1, -1)) -> np.ndarray:
    """亚像素角点精化（codex R4 必补）"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    pts = corners.astype(np.float32).reshape(-1, 1, 2)
    refined = cv2.cornerSubPix(gray, pts, win_size, zero_zone, criteria)
    return refined.reshape(-1, 2)


# ============ HOG 行人检测（codex R4 必补） ============
class HOGPersonDetector:
    """OpenCV 内置 HOG 行人检测器（默认 SVM 已训练）.

    比 YOLO 慢且精度低，但**零依赖、CPU 直接跑、K230 也能跑**.
    """

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, img: np.ndarray, win_stride: tuple = (8, 8),
                 padding: tuple = (16, 16), scale: float = 1.05) -> tuple:
        """返回 (rects, weights)
        rects: (N, 4) xyxy；weights: (N,) score
        """
        rects, weights = self.hog.detectMultiScale(
            img, winStride=win_stride, padding=padding, scale=scale,
        )
        return rects, weights


# ============ FAST ============
def fast_keypoints(img: np.ndarray, threshold: int = 25,
                     nonmax_suppression: bool = True) -> List[cv2.KeyPoint]:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fast = cv2.FastFeatureDetector_create(threshold=threshold,
                                            nonmaxSuppression=nonmax_suppression)
    return fast.detect(gray, None)


# ============ ORB（默认 P0，免费） ============
class ORBExtractor:
    """ORB 特征 + 描述符"""

    def __init__(self, n_features: int = 500):
        self.orb = cv2.ORB_create(n_features)

    def detect_and_compute(self, img: np.ndarray):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, desc = self.orb.detectAndCompute(gray, None)
        return kp, desc


# ============ BRISK ============
class BRISKExtractor:
    def __init__(self, threshold: int = 30):
        self.brisk = cv2.BRISK_create(threshold)

    def detect_and_compute(self, img: np.ndarray):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return self.brisk.detectAndCompute(gray, None)


# ============ AKAZE ============
class AKAZEExtractor:
    def __init__(self):
        self.akaze = cv2.AKAZE_create()

    def detect_and_compute(self, img: np.ndarray):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return self.akaze.detectAndCompute(gray, None)


# ============ SIFT (主线 4.4+) ============
def make_sift():
    """SIFT 已进 OpenCV 主线（专利过期）"""
    try:
        return cv2.SIFT_create()
    except AttributeError:
        # 老版本 opencv 在 contrib 里
        return cv2.xfeatures2d.SIFT_create()


# ============ 工具 ============
def draw_keypoints(img: np.ndarray, keypoints, color=(0, 255, 0)) -> np.ndarray:
    return cv2.drawKeypoints(img, keypoints, None, color=color,
                              flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
