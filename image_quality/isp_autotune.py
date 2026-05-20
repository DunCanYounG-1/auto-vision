#!/usr/bin/env python3
"""image_quality/isp_autotune.py — ISP 参数自动调优.

codex R2 红线："仅做无模型/轻策略，模型型增强进 P1"

策略:
    1. v4l2-ctl (USB UVC) — Linux 通用
    2. nvargus (Jetson MIPI-CSI) — gst aelock/awblock/exposurerange
    3. K230 CanMV sensor — set_exposure / set_auto_exposure
    4. MaixPy camera — exposure() / gain() / awb()

不做：HDR 合成、超分、模型型去噪.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("auto_vision.image_quality")


@dataclass
class ISPParams:
    """ISP 标准参数（跨平台共享）"""
    exposure_us: Optional[int] = None     # 曝光时间（微秒）
    gain_db: Optional[float] = None       # 增益（dB）
    awb_lock: bool = False                # 锁定白平衡
    awb_temperature: Optional[int] = None # 色温（K）
    brightness: Optional[int] = None
    contrast: Optional[int] = None
    saturation: Optional[int] = None


# ============ v4l2 ============
def apply_v4l2(device: str, params: ISPParams):
    """通过 v4l2-ctl 应用参数（USB UVC）"""
    if shutil.which("v4l2-ctl") is None:
        logger.warning("v4l2-ctl not found; sudo apt install v4l-utils")
        return False
    cmds = []
    if params.exposure_us is not None:
        cmds.append(["v4l2-ctl", "-d", device, "--set-ctrl=exposure_auto=1"])
        cmds.append(["v4l2-ctl", "-d", device, f"--set-ctrl=exposure_absolute={params.exposure_us // 100}"])
    if params.awb_lock and params.awb_temperature:
        cmds.append(["v4l2-ctl", "-d", device, "--set-ctrl=white_balance_temperature_auto=0"])
        cmds.append(["v4l2-ctl", "-d", device, f"--set-ctrl=white_balance_temperature={params.awb_temperature}"])
    if params.brightness is not None:
        cmds.append(["v4l2-ctl", "-d", device, f"--set-ctrl=brightness={params.brightness}"])
    if params.contrast is not None:
        cmds.append(["v4l2-ctl", "-d", device, f"--set-ctrl=contrast={params.contrast}"])
    if params.saturation is not None:
        cmds.append(["v4l2-ctl", "-d", device, f"--set-ctrl=saturation={params.saturation}"])

    for c in cmds:
        try:
            subprocess.run(c, check=False, capture_output=True)
        except Exception as e:
            logger.warning(f"v4l2 cmd fail: {c} ({e})")
    return True


# ============ Jetson nvargus ============
def jetson_gst_pipeline(params: ISPParams,
                         width: int = 1280, height: int = 720, fps: int = 30) -> str:
    """生成 GStreamer pipeline 字符串（含 ISP 参数）"""
    parts = ["nvarguscamerasrc sensor-id=0"]
    if params.awb_lock:
        parts.append("aelock=true awblock=true")
    if params.gain_db is not None:
        # gain 1-16
        g = max(1.0, min(16.0, 10 ** (params.gain_db / 20)))
        parts.append(f"gainrange='{g} {g}'")
    if params.exposure_us is not None:
        ns = params.exposure_us * 1000
        parts.append(f"exposuretimerange='{ns} {ns}'")
    parts.append(f"! 'video/x-raw(memory:NVMM),width={width},height={height},framerate={fps}/1'")
    parts.append("! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true sync=false")
    return " ".join(parts)


# ============ 自动调优策略 ============
def autotune_indoor() -> ISPParams:
    """室内人形检测推荐"""
    return ISPParams(exposure_us=8000, gain_db=6, awb_lock=True, awb_temperature=4500,
                     brightness=0, contrast=10, saturation=0)


def autotune_outdoor() -> ISPParams:
    """室外（强光）"""
    return ISPParams(exposure_us=2000, gain_db=0, awb_lock=True, awb_temperature=5600,
                     brightness=-5, contrast=5, saturation=10)


def autotune_lowlight() -> ISPParams:
    """低光"""
    return ISPParams(exposure_us=30000, gain_db=12, awb_lock=False,
                     brightness=10, contrast=15, saturation=0)


SCENE_PROFILES = {
    "indoor": autotune_indoor,
    "outdoor": autotune_outdoor,
    "lowlight": autotune_lowlight,
}


def apply_scene(scene: str, platform: str, device: Optional[str] = None) -> bool:
    """一键应用场景配置"""
    if scene not in SCENE_PROFILES:
        logger.warning(f"unknown scene: {scene}; use {list(SCENE_PROFILES)}")
        return False
    params = SCENE_PROFILES[scene]()
    if platform == "jetson_orin_nano_super":
        logger.info(f"[isp/{platform}] use gst pipeline:\n  {jetson_gst_pipeline(params)}")
        return True
    if platform in ("rk3588", "rk3576"):
        return apply_v4l2(device or "/dev/video0", params)
    if platform in ("k230", "maixcam", "maixcam2"):
        logger.info(f"[isp/{platform}] 板端在 main.py 调 sensor/cam.set_exposure(...) 等 API")
        return True
    return False


def _cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="indoor", choices=list(SCENE_PROFILES))
    ap.add_argument("--platform", required=True)
    ap.add_argument("--device", default="/dev/video0")
    args = ap.parse_args()
    return 0 if apply_scene(args.scene, args.platform, args.device) else 1


if __name__ == "__main__":
    import sys
    sys.exit(_cli())
