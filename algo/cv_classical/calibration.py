"""algo/cv_classical/calibration.py — 相机标定 & 去畸变.

棋盘格标定 + undistort 表预生成（运行时只 remap，快）
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def calibrate_camera_from_chessboards(
    image_paths: List[str],
    pattern_size: Tuple[int, int] = (9, 6),
    square_mm: float = 25.0,
) -> dict:
    """从一组棋盘格照片标定相机.

    Returns dict:
        K           内参矩阵 (3,3)
        dist        畸变系数 (5,) k1,k2,p1,p2,k3
        rvecs/tvecs 每张外参
        rms         重投影误差 (像素)
    """
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_mm

    obj_points, img_points = [], []
    img_size = None
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        obj_points.append(objp)
        img_points.append(corners)
        img_size = gray.shape[::-1]
    if not obj_points or img_size is None:
        raise RuntimeError("无有效棋盘格图像")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
    return {"K": K, "dist": dist, "rvecs": rvecs, "tvecs": tvecs, "rms": float(rms),
            "img_size": img_size, "n_imgs": len(obj_points)}


def save_calibration(path: str, K: np.ndarray, dist: np.ndarray, img_size: Tuple[int, int]):
    np.savez(path, K=K, dist=dist, img_size=img_size)


def load_calibration(path: str) -> dict:
    d = np.load(path)
    return {"K": d["K"], "dist": d["dist"], "img_size": tuple(d["img_size"])}


# ============ 去畸变 remap（预计算 LUT）============
class Undistorter:
    """用预计算的 map1/map2 跑 remap，比每帧 undistort 快 5×"""

    def __init__(self, K: np.ndarray, dist: np.ndarray, img_size: Tuple[int, int],
                  alpha: float = 0.0):
        self.K = K
        self.dist = dist
        self.img_size = img_size
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, img_size, alpha)
        self.new_K = new_K
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            K, dist, None, new_K, img_size, cv2.CV_16SC2,
        )

    def undistort(self, image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR)


def quick_undistort(image: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """单帧 undistort（不复用 LUT，慢但简单）"""
    return cv2.undistort(image, K, dist)


# ============ 三角测量（codex R4.1: 从 stitching 迁出别名）============
def triangulate_points(P1: np.ndarray, P2: np.ndarray,
                         pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """已知投影矩阵 + 匹配点 → 3D 点 (N, 3)"""
    pts1 = np.asarray(pts1, dtype=np.float32).T
    pts2 = np.asarray(pts2, dtype=np.float32).T
    pts4d = cv2.triangulatePoints(P1, P2, pts1, pts2)
    return (pts4d[:3] / pts4d[3:4]).T


# ============ 立体相机标定 ============
def stereo_calibrate(left_imgs: List[str], right_imgs: List[str],
                      pattern_size: Tuple[int, int] = (9, 6),
                      square_mm: float = 25.0) -> dict:
    """双目标定：返回 R, T, E, F 以及 stereo rectify maps"""
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_mm

    obj_points, img_pts_l, img_pts_r = [], [], []
    size = None
    for pl, pr in zip(left_imgs, right_imgs):
        l = cv2.imread(pl); r = cv2.imread(pr)
        if l is None or r is None: continue
        gl = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
        okl, cl = cv2.findChessboardCorners(gl, pattern_size, None)
        okr, cr = cv2.findChessboardCorners(gr, pattern_size, None)
        if not (okl and okr): continue
        obj_points.append(objp)
        img_pts_l.append(cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1),
                                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)))
        img_pts_r.append(cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1),
                                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)))
        size = gl.shape[::-1]
    # 单目内参
    _, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_pts_l, size, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_pts_r, size, None, None)
    # 立体外参
    rms, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
        obj_points, img_pts_l, img_pts_r, K1, D1, K2, D2, size,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    # rectify
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T)
    return {"K1": K1, "D1": D1, "K2": K2, "D2": D2, "R": R, "T": T,
            "E": E, "F": F, "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
            "rms": float(rms), "img_size": size}
