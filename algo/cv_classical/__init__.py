"""algo/cv_classical/ — 经典 CV 算法库（OpenCV 薄包装 + 平台 capability）.

R3-G2 新增（响应 codex 30+ 算法清单 + 用户"IPM 等经典算法不足"）.

模块组织：
    geometry.py     IPM 逆透视 / homography / affine / warp / undistort
    calibration.py  相机标定 / 棋盘格 / undistort 表
    filters.py      gauss / median / bilateral / CLAHE / 直方图均衡
    edges.py        Canny / Sobel / Laplacian / Scharr
    morphology.py   erode/dilate/open/close/tophat/skeleton
    shape.py        Hough lines/circles / contours / 连通域
    features.py     Harris / FAST / ORB / BRISK / AKAZE
    matching.py     template match / BF / FLANN / RANSAC
    motion.py       Lucas-Kanade / Farneback / DIS / MOG2 / KNN
    stereo.py       StereoBM / StereoSGBM / 视差 → 深度
    segmentation_classical.py  watershed / grabcut / 颜色 / 距离变换
    quality.py      BRISQUE / NIQE / Laplacian variance (blur 检测)
    lane.py         车道线检测 (IPM + Hough 组合)

设计原则：
    1. 所有函数接受 BGR ndarray，输出 ndarray 或结构化结果
    2. 平台 capability 矩阵：K230/MaixCAM 关重型算法（SLAM/稠密光流）
    3. 上游不重写：90% 调 cv2.* 直通，10% 是组合/胶水
"""
from . import _utils
from . import geometry
from . import calibration
from . import filters
from . import edges
from . import morphology
from . import shape
from . import features
from . import matching
from . import motion
from . import stereo
from . import segmentation_classical
from . import quality
from . import lane
# R4 新增（codex 必补）
from . import pyramid
from . import registration
from . import markers
from . import stitching
# V 批新增（grok 竞赛/工业算法扩充）
from . import blob
from . import shapes
from . import measure
from . import line_follow
from . import laser
from . import trackers
from . import barcode
from . import caliper
from . import defect
from . import meter
from . import dehaze

__all__ = [
    "_utils",
    "geometry", "calibration", "filters", "edges", "morphology",
    "shape", "features", "matching", "motion", "stereo",
    "segmentation_classical", "quality", "lane",
    # R4
    "pyramid", "registration", "markers", "stitching",
    # V (竞赛/工业)
    "blob", "shapes", "measure", "line_follow", "laser",
    "trackers", "barcode", "caliper", "defect", "meter", "dehaze",
]


# ============ 全局平台 capability ============
PLATFORM_CV_CAPABILITY = {
    "k230": {
        # P0 经典轻量 OK，P1+ 大多关
        "heavy_motion": False,      # Farneback / DIS 关
        "stereo": False,            # SGBM 关（无内存）
        "slam": False,
        "homography_estim": True,
        "lane": True,               # IPM + Hough 都 OK
        "max_imgsz": 320,
    },
    "maixcam": {
        "heavy_motion": False,
        "stereo": False,
        "slam": False,
        "homography_estim": True,
        "lane": True,
        "max_imgsz": 320,
    },
    "maixcam2": {
        "heavy_motion": True,
        "stereo": True,             # AX620E 跑得起 SGBM
        "slam": False,
        "homography_estim": True,
        "lane": True,
        "max_imgsz": 640,
    },
    "rk3588": {
        "heavy_motion": True,
        "stereo": True,
        "slam": True,
        "homography_estim": True,
        "lane": True,
        "max_imgsz": 1280,
    },
    "jetson_orin_nano_super": {
        "heavy_motion": True,
        "stereo": True,
        "slam": True,
        "homography_estim": True,
        "lane": True,
        "max_imgsz": 1920,
    },
    "pc": {
        "heavy_motion": True,
        "stereo": True,
        "slam": True,
        "homography_estim": True,
        "lane": True,
        "max_imgsz": 4096,
    },
}

# codex G3.1：单一权威平台清单源（从 platform_registry 同步）
# 任何模块新增平台，必须先改 platform_registry.CANONICAL_PLATFORMS


def check_capability(platform: str, feature: str) -> bool:
    """检查平台是否支持某经典 CV 特性，False 则上层应跳过/降级"""
    return PLATFORM_CV_CAPABILITY.get(platform, {}).get(feature, True)
