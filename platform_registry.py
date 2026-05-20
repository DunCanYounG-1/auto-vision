#!/usr/bin/env python3
"""platform_registry.py — 单一平台事实源（codex G3 架构修复）.

收敛 4 个分散事实源：
    - adapters._REGISTRY
    - algo.detection.PLATFORM_CAPABILITY
    - algo.cv_classical.PLATFORM_CV_CAPABILITY
    - policies/device_profile.yaml + task_policy.yaml

提供:
    PLATFORMS            ★ 单一权威清单
    normalize_platform() ★ 别名解析（任何模块都先 resolve）
    is_supported_platform()
    get_canonical()
"""

from __future__ import annotations

from typing import List, Optional


# ============ 单一权威平台清单 ============
CANONICAL_PLATFORMS = (
    "k230",
    "maixcam",
    "maixcam2",
    "rk3588",
    "jetson_orin_nano_super",
    "pc",                # 开发调试模式
)


# 别名 → 主键
PLATFORM_ALIASES = {
    # MaixCAM Pro 走 MaixCAM 配置
    "maixcam_pro": "maixcam",
    "maixcam-pro": "maixcam",
    # RK3576 走 RK3588 配置（NPU 算力差，capability gate 自适应）
    "rk3576": "rk3588",
    # Jetson 老板归一
    "jetson_legacy": "jetson_orin_nano_super",
    "jetson_nano": "jetson_orin_nano_super",     # 老 Jetson Nano 4GB
    "jetson_orin_nano": "jetson_orin_nano_super",
    "jetson": "jetson_orin_nano_super",
    # 大小写/连字符容忍
    "K230": "k230",
    "MaixCAM": "maixcam",
    "MaixCAM2": "maixcam2",
    "RK3588": "rk3588",
}


def normalize_platform(name: Optional[str]) -> Optional[str]:
    """所有模块调用前先 resolve 一次（codex G3.1 强制）.

    Args:
        name: 用户输入或自动探测的平台名

    Returns:
        canonical name 或 None（不识别）
    """
    if name is None:
        return None
    # 1. 精确匹配
    if name in CANONICAL_PLATFORMS:
        return name
    # 2. 别名匹配
    if name in PLATFORM_ALIASES:
        return PLATFORM_ALIASES[name]
    # 3. 小写后再试
    lname = name.lower().replace("-", "_")
    if lname in CANONICAL_PLATFORMS:
        return lname
    if lname in PLATFORM_ALIASES:
        return PLATFORM_ALIASES[lname]
    return None


def is_supported_platform(name: str) -> bool:
    return normalize_platform(name) is not None


def get_canonical() -> List[str]:
    """单一权威清单（供 schema / capability / adapter 引用）"""
    return list(CANONICAL_PLATFORMS)


def all_known_names() -> List[str]:
    """canonical + 全部别名（供 schema 校验白名单）"""
    return list(CANONICAL_PLATFORMS) + list(PLATFORM_ALIASES.keys())
