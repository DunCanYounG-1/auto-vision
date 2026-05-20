"""algo/cv_classical/_utils.py — 统一输入校验 + capability gate.

codex R4 必修：
    1. validate_image 防 None / empty / 错误 dtype
    2. capability_gate 装饰器在重型算法上检查平台预算
    3. opencv 版本/contrib 特性 feature-detect
    4. 统一返回 dict 契约

参考：用于 motion/stereo/segmentation_classical/lane/geometry/features 等模块.
"""

from __future__ import annotations

import functools
import logging
import warnings
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("auto_vision.cv_classical.utils")


# ============ 1) validate_image ============
def validate_image(img: Any, gray_ok: bool = True,
                     dtype: Any = np.uint8, name: str = "img") -> np.ndarray:
    """统一入口校验. 失败抛 ValueError 而非默默崩.

    Args:
        img: 待校验对象
        gray_ok: 是否允许单通道（False 则强制 3 通道）
        dtype: 期望 dtype；不符则尝试 cast
        name: 报错时变量名
    """
    if img is None:
        raise ValueError(f"{name} is None")
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{name} must be ndarray, got {type(img)}")
    if img.size == 0:
        raise ValueError(f"{name} is empty")
    if img.ndim == 2 and not gray_ok:
        raise ValueError(f"{name} must be 3-channel, got 2D")
    if img.ndim not in (2, 3):
        raise ValueError(f"{name} ndim must be 2 or 3, got {img.ndim}")
    if dtype is not None and img.dtype != dtype:
        try:
            img = img.astype(dtype)
        except Exception as e:
            raise TypeError(f"{name} dtype cast {img.dtype}→{dtype} fail: {e}")
    return img


# ============ 2) capability_gate 装饰器 ============
def capability_gate(feature: str,
                      heavy_imgsz: Optional[int] = None,
                      fallback: Optional[Callable] = None):
    """重型算法的 capability gate.

    Usage:
        @capability_gate("heavy_motion", heavy_imgsz=720,
                         fallback=lambda *a, **kw: ("LK 稀疏替代", None))
        def farneback_flow(prev_gray, cur_gray, ...):
            ...

    Args:
        feature: PLATFORM_CV_CAPABILITY[platform] 内的 key
        heavy_imgsz: 若提供，输入 max(H,W) 超过此值视为 heavy（即使平台支持）
        fallback: 当 capability fail 时调用的退化实现
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapped(*args, platform: Optional[str] = None, **kwargs):
            if platform is not None:
                # lazy import 避免循环
                from . import PLATFORM_CV_CAPABILITY
                # codex G3.1：先 normalize_platform，让别名（maixcam_pro 等）也能 gate
                try:
                    import sys as _sys, os as _os
                    _root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
                    _sys.path.insert(0, _root)
                    from platform_registry import normalize_platform
                    platform = normalize_platform(platform) or platform
                except Exception:
                    pass
                cap = PLATFORM_CV_CAPABILITY.get(platform, {})
                allowed = cap.get(feature, True)
                max_imgsz = cap.get("max_imgsz", 99999)
                # 输入图大小检查
                first_img = args[0] if args else None
                if isinstance(first_img, np.ndarray):
                    cur_sz = max(first_img.shape[:2])
                    if cur_sz > max_imgsz:
                        warnings.warn(
                            f"[{fn.__name__}] input {cur_sz}px > platform {platform} max {max_imgsz}; "
                            f"resizing"
                        )
                        scale = max_imgsz / cur_sz
                        first_img = cv2.resize(first_img,
                                                (int(first_img.shape[1] * scale),
                                                 int(first_img.shape[0] * scale)))
                        args = (first_img,) + args[1:]
                # heavy 特性 gate
                if not allowed:
                    msg = (f"[{fn.__name__}] feature '{feature}' disabled on {platform}; "
                           f"{'using fallback' if fallback else 'returning None'}")
                    warnings.warn(msg)
                    if fallback:
                        return fallback(*args, **kwargs)
                    return None
                # heavy_imgsz 软警告（heavy 算法 + 大图）
                if heavy_imgsz and isinstance(first_img, np.ndarray):
                    if max(first_img.shape[:2]) > heavy_imgsz:
                        warnings.warn(
                            f"[{fn.__name__}] {max(first_img.shape[:2])}px > heavy_imgsz {heavy_imgsz}; "
                            f"consider downscale"
                        )
            return fn(*args, **kwargs)
        return wrapped
    return decorator


# ============ 3) OpenCV 特性 feature-detect ============
_FEATURE_CACHE: dict = {}


def has_cv_feature(feature: str) -> bool:
    """检查 OpenCV 版本/contrib 模块是否带某 feature.

    支持: 'SIFT', 'DIS', 'BRISQUE', 'thinning', 'SLIC', 'aruco', 'stitcher', 'HOG'
    """
    if feature in _FEATURE_CACHE:
        return _FEATURE_CACHE[feature]

    ok = False
    try:
        if feature == "SIFT":
            ok = hasattr(cv2, "SIFT_create") or (
                hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"))
        elif feature == "DIS":
            ok = hasattr(cv2, "DISOpticalFlow_create")
        elif feature == "BRISQUE":
            ok = hasattr(cv2, "quality") and hasattr(cv2.quality, "QualityBRISQUE_create")
        elif feature == "thinning":
            ok = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning")
        elif feature == "SLIC":
            ok = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "createSuperpixelSLIC")
        elif feature == "aruco":
            ok = hasattr(cv2, "aruco")
        elif feature == "stitcher":
            ok = hasattr(cv2, "Stitcher_create") or hasattr(cv2, "createStitcher")
        elif feature == "HOG":
            ok = hasattr(cv2, "HOGDescriptor")
        elif feature == "AKAZE":
            ok = hasattr(cv2, "AKAZE_create")
    except Exception as e:
        logger.warning(f"feature check {feature} error: {e}")
        ok = False
    _FEATURE_CACHE[feature] = ok
    return ok


# ============ 4) 统一返回 dict 契约 (R4.1 固定 6 字段) ============
def make_result(ok: bool, result: Any = None,
                  meta: Optional[dict] = None,
                  warnings: Optional[list] = None,
                  fallback: Optional[str] = None,
                  error: Optional[str] = None,
                  **extra) -> dict:
    """复杂算法的统一返回结构 (R4.1 fixed schema).

    固定字段（消费端可稳定依赖）:
        ok: bool 主成败
        result: Any 主产物
        meta: dict 附加信息（耗时/参数/形状...）
        warnings: list[str] 非致命警告
        fallback: str 已发生的降级名称（None = 未降级）
        error: str 失败原因（ok=False 时）

    extra: 模块特有附加字段（如 cc/warped），允许但消费端按需读取
    """
    return {
        "ok": ok,
        "result": result,
        "meta": meta or {},
        "warnings": warnings or [],
        "fallback": fallback,
        "error": error,
        **extra,
    }


def safe_call(fn: Callable, *args, default=None, **kwargs):
    """try/except 包装，失败返 default + warning"""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        warnings.warn(f"safe_call({fn.__name__}) failed: {e}")
        return default


# ============ 5) 常用辅助 ============
def to_gray(img: np.ndarray) -> np.ndarray:
    """统一灰度化"""
    img = validate_image(img)
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def downscale_to_max(img: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    """缩到最长边 ≤ max_side，返回 (resized, scale)"""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        return cv2.resize(img, (int(w * s), int(h * s))), s
    return img, 1.0
