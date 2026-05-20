"""algo/cv_classical/motion.py — 光流 / 背景建模.

P0: Lucas-Kanade (稀疏) + MOG2 背景建模
P1: Farneback (稠密) / DIS / KNN
P2: RAFT-lite DL（不在 R3，留接口）
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from ._utils import capability_gate, validate_image, to_gray, has_cv_feature


# ============ 稀疏光流 Lucas-Kanade（K230 都跑得动）============
class LucasKanadeFlow:
    """KLT 稀疏光流跟踪器"""

    def __init__(self, max_corners: int = 100, quality: float = 0.3,
                  min_dist: int = 7, win_size: Tuple[int, int] = (15, 15)):
        self.feature_params = dict(maxCorners=max_corners, qualityLevel=quality,
                                     minDistance=min_dist, blockSize=7)
        self.lk_params = dict(winSize=win_size, maxLevel=2,
                               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        self.prev_gray = None
        self.p0 = None

    def reset(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.prev_gray = gray
        self.p0 = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)

    def step(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """返回 (旧点位置, 新点位置)，两者一一对应已过滤"""
        if self.prev_gray is None or self.p0 is None:
            self.reset(frame); return None, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.p0, None, **self.lk_params)
        if p1 is None:
            self.reset(frame); return None, None
        good_new = p1[st == 1]
        good_old = self.p0[st == 1]
        self.prev_gray = gray
        self.p0 = good_new.reshape(-1, 1, 2)
        return good_old, good_new


# ============ 稠密光流 Farneback (heavy, K230/MaixCAM 自动 fallback) ============
@capability_gate("heavy_motion", heavy_imgsz=720)
def farneback_flow(prev_gray: np.ndarray, cur_gray: np.ndarray,
                     pyr_scale: float = 0.5, levels: int = 3,
                     winsize: int = 15, iterations: int = 3,
                     poly_n: int = 5, poly_sigma: float = 1.2) -> np.ndarray:
    """稠密光流，每像素 (dx, dy). 低端平台自动跳过"""
    return cv2.calcOpticalFlowFarneback(prev_gray, cur_gray, None,
                                          pyr_scale, levels, winsize, iterations,
                                          poly_n, poly_sigma, 0)


@capability_gate("heavy_motion", heavy_imgsz=720)
def dis_flow(prev_gray: np.ndarray, cur_gray: np.ndarray,
              preset: int = None) -> Optional[np.ndarray]:
    """DIS 光流，比 Farneback 快. 需 opencv-contrib 4.5+"""
    if not has_cv_feature("DIS"):
        import warnings
        warnings.warn("cv2.DISOpticalFlow 不可用，需 opencv-contrib；回退 farneback")
        return farneback_flow(prev_gray, cur_gray)
    if preset is None:
        preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    dis = cv2.DISOpticalFlow_create(preset)
    return dis.calc(prev_gray, cur_gray, None)


def flow_to_color(flow: np.ndarray) -> np.ndarray:
    """光流可视化"""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ============ 背景减除 ============
class BgSubtractorMOG2:
    def __init__(self, history: int = 500, var_threshold: float = 16,
                  detect_shadows: bool = True):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history, var_threshold, detect_shadows)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return self.subtractor.apply(frame)


class BgSubtractorKNN:
    def __init__(self, history: int = 500, dist2_threshold: float = 400):
        self.subtractor = cv2.createBackgroundSubtractorKNN(history, dist2_threshold)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return self.subtractor.apply(frame)


# ============ 帧差法 / 三帧差分 ============
def frame_diff(prev_gray: np.ndarray, cur_gray: np.ndarray,
               thresh: int = 25, blur: int = 5) -> np.ndarray:
    """两帧差分运动 mask"""
    if blur:
        prev_gray = cv2.GaussianBlur(prev_gray, (blur, blur), 0)
        cur_gray = cv2.GaussianBlur(cur_gray, (blur, blur), 0)
    diff = cv2.absdiff(prev_gray, cur_gray)
    _, mask = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def three_frame_diff(f1: np.ndarray, f2: np.ndarray, f3: np.ndarray,
                     thresh: int = 25) -> np.ndarray:
    """三帧差分（抗拖影，比两帧准）. 输入三帧灰度（连续）"""
    d1 = cv2.absdiff(f1, f2)
    d2 = cv2.absdiff(f2, f3)
    _, m1 = cv2.threshold(d1, thresh, 255, cv2.THRESH_BINARY)
    _, m2 = cv2.threshold(d2, thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(m1, m2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


class MotionDetector:
    """帧差法运动检测器（自动维护前帧）"""

    def __init__(self, method: str = "frame_diff", thresh: int = 25):
        self.method = method
        self.thresh = thresh
        self._prev = None

    def detect(self, frame: np.ndarray) -> Optional[np.ndarray]:
        gray = to_gray(frame)
        if self._prev is None:
            self._prev = gray
            return None
        mask = frame_diff(self._prev, gray, self.thresh)
        self._prev = gray
        # 返回运动区域 bbox 列表
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return mask


# ============ Kalman 滤波（位置预测 / 平滑）============
class KalmanFilter2D:
    """常用于平滑 detector 输出的位置（x, y, vx, vy）"""

    def __init__(self, process_noise: float = 1e-3, measure_noise: float = 1e-1):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                          [0, 1, 0, 1],
                                          [0, 0, 1, 0],
                                          [0, 0, 0, 1]], dtype=np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                           [0, 1, 0, 0]], dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.kf = kf

    def predict(self) -> np.ndarray:
        return self.kf.predict()[:2].flatten()

    def correct(self, measure_xy: np.ndarray) -> np.ndarray:
        m = np.array(measure_xy, dtype=np.float32).reshape(2, 1)
        return self.kf.correct(m)[:2].flatten()
