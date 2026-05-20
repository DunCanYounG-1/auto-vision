"""algo/cv_classical/markers.py — ArUco / AprilTag 标记检测 (codex R4 必补).

P1: ArUco 内置 OpenCV，可定位 + 姿态估计
AprilTag: 需要 contrib（aruco 子模块也支持）
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from ._utils import validate_image, has_cv_feature, make_result


# ============ ArUco ============
ARUCO_DICTS = {
    "DICT_4X4_50": "DICT_4X4_50",
    "DICT_5X5_100": "DICT_5X5_100",
    "DICT_6X6_250": "DICT_6X6_250",
    "DICT_7X7_1000": "DICT_7X7_1000",
    "DICT_ARUCO_ORIGINAL": "DICT_ARUCO_ORIGINAL",
    # AprilTag families
    "DICT_APRILTAG_16h5": "DICT_APRILTAG_16h5",
    "DICT_APRILTAG_25h9": "DICT_APRILTAG_25h9",
    "DICT_APRILTAG_36h11": "DICT_APRILTAG_36h11",
}


def detect_aruco(image: np.ndarray,
                   dict_name: str = "DICT_6X6_250") -> dict:
    """检测 ArUco / AprilTag 标记.

    Returns dict:
        ok, corners (List[(4,2)]), ids (List[int])
    """
    if not has_cv_feature("aruco"):
        return make_result(False, error="cv2.aruco 不可用，需 opencv-contrib")

    image = validate_image(image)
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    try:
        # OpenCV 4.7+ 新 API
        d_id = getattr(cv2.aruco, dict_name, None)
        if d_id is None:
            return make_result(False, error=f"unknown dict {dict_name}")
        aruco_dict = cv2.aruco.getPredefinedDictionary(d_id)
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, rejected = detector.detectMarkers(gray)
    except AttributeError:
        # OpenCV 4.6 老 API
        aruco_dict = cv2.aruco.Dictionary_get(getattr(cv2.aruco, dict_name))
        params = cv2.aruco.DetectorParameters_create()
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    if ids is None:
        return make_result(True, result=[], ids=[])
    return make_result(True,
                        result=[c.reshape(4, 2) for c in corners],
                        ids=ids.flatten().tolist())


def estimate_aruco_pose(corners_list: List[np.ndarray],
                          marker_length_m: float,
                          camera_matrix: np.ndarray,
                          dist_coeffs: np.ndarray) -> List[Tuple]:
    """已知标记物理尺寸 + 内参 → 估计每个标记的 rvec, tvec"""
    if not has_cv_feature("aruco"):
        return []
    rvecs_tvecs = []
    for c in corners_list:
        c4 = c.reshape(1, 4, 2).astype(np.float32)
        try:
            rv, tv, _ = cv2.aruco.estimatePoseSingleMarkers(c4, marker_length_m,
                                                              camera_matrix, dist_coeffs)
            rvecs_tvecs.append((rv[0], tv[0]))
        except Exception:
            continue
    return rvecs_tvecs


def draw_aruco(image: np.ndarray, corners: List[np.ndarray],
                 ids: List[int]) -> np.ndarray:
    """绘制检测出的 ArUco"""
    if not corners:
        return image
    out = image.copy()
    cv2.aruco.drawDetectedMarkers(out,
                                    [c.reshape(1, 4, 2).astype(np.float32) for c in corners],
                                    np.array(ids).reshape(-1, 1) if ids else None)
    return out


def generate_aruco(dict_name: str = "DICT_6X6_250",
                    marker_id: int = 0, size_pixels: int = 200) -> np.ndarray:
    """生成 ArUco 标记图像（打印用）"""
    if not has_cv_feature("aruco"):
        raise RuntimeError("cv2.aruco 不可用")
    try:
        aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
        img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_pixels)
    except AttributeError:
        aruco_dict = cv2.aruco.Dictionary_get(getattr(cv2.aruco, dict_name))
        img = cv2.aruco.drawMarker(aruco_dict, marker_id, size_pixels)
    return img
