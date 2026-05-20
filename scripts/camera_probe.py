#!/usr/bin/env python3
"""camera_probe: 板端摄像头自检，回传一帧 JPEG 到本地。

为什么需要：每次上板第一步都要确认"摄像头通了吗"，否则后续推理无意义。
覆盖：USB UVC、MIPI-CSI、Jetson nvarguscamera、MaixPy camera、CanMV sensor

用法:
    # 通用 (UVC)
    python camera_probe.py --alias rk3588-prod --target rk3588 --output frame.jpg

    # Jetson MIPI-CSI (nvargus)
    python camera_probe.py --alias jetson-dev --target jetson --csi --output frame.jpg

    # K230 CanMV：仅引导上板 REPL（探测器不能直接抓）
    python camera_probe.py --alias k230-01 --target k230   # 引导显示步骤
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


SSH_SKILL_DIR = Path(os.path.expanduser("~/.claude/skills/ssh-skill/scripts"))
EXECUTE = SSH_SKILL_DIR / "ssh_execute.py"
DOWNLOAD = SSH_SKILL_DIR / "ssh_download.py"


def ssh_exec(alias: str, cmd: str, timeout: int = 30) -> tuple[int, str, str]:
    r = subprocess.run(
        ["python", str(EXECUTE), alias, cmd, "--timeout", str(timeout)],
        capture_output=True, text=True,
    )
    try:
        j = json.loads(r.stdout)
        return j.get("exit_code", -1), j.get("stdout", ""), j.get("stderr", "")
    except json.JSONDecodeError:
        return r.returncode, r.stdout, r.stderr


def ssh_download(alias: str, remote: str, local: str) -> bool:
    env = os.environ.copy()
    env["MSYS_NO_PATHCONV"] = "1"
    r = subprocess.run(
        ["python", str(DOWNLOAD), alias, remote, local],
        env=env,
    )
    return r.returncode == 0


# ---------- Linux 通用 UVC（rk3588 / jetson 用 v4l2）----------
def probe_uvc_v4l2(alias: str, output: str) -> int:
    code, out, _ = ssh_exec(alias, "ls /dev/video* 2>/dev/null")
    if code != 0 or not out.strip():
        print("[err] 未发现 /dev/video* 设备", file=sys.stderr)
        return 1
    print(f"[devices] {out.strip()}")

    code, _, err = ssh_exec(alias, "which v4l2-ctl ffmpeg")
    if code != 0:
        print("[hint] 安装: sudo apt install v4l-utils ffmpeg", file=sys.stderr)

    # 用 ffmpeg 抓一帧
    remote_jpg = "/tmp/auto_vison_probe.jpg"
    cmd = (f"ffmpeg -y -hide_banner -loglevel error "
           f"-f v4l2 -i /dev/video0 -frames:v 1 -update 1 {remote_jpg}")
    code, _, err = ssh_exec(alias, cmd, timeout=30)
    if code != 0:
        # ffmpeg 装了但可能权限问题，尝试 gst-launch
        cmd = (f"gst-launch-1.0 -e v4l2src device=/dev/video0 num-buffers=1 ! "
               f"jpegenc ! filesink location={remote_jpg}")
        code, _, err = ssh_exec(alias, cmd, timeout=30)
        if code != 0:
            print(f"[err] 抓帧失败: {err}", file=sys.stderr)
            return 1
    if ssh_download(alias, remote_jpg, output):
        print(f"[ok] 已保存 {output}")
        return 0
    return 1


# ---------- Jetson MIPI-CSI (nvargus) ----------
def probe_jetson_csi(alias: str, output: str) -> int:
    remote_jpg = "/tmp/auto_vison_probe.jpg"
    cmd = (f"gst-launch-1.0 -e nvarguscamerasrc num-buffers=1 ! "
           f"'video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1' ! "
           f"nvvidconv ! jpegenc ! filesink location={remote_jpg}")
    code, _, err = ssh_exec(alias, cmd, timeout=30)
    if code != 0:
        print(f"[err] nvarguscamera 抓帧失败: {err}", file=sys.stderr)
        print("[hint] 检查 IMX219/IMX477 是否正确连接，nvgstcapture-1.0 能否打开", file=sys.stderr)
        return 1
    if ssh_download(alias, remote_jpg, output):
        print(f"[ok] 已保存 {output}")
        return 0
    return 1


# ---------- MaixCAM 板端 MaixPy 摄像头 ----------
def probe_maixcam(alias: str, output: str) -> int:
    """MaixCAM 上跑 MaixPy 一行代码抓帧"""
    script = (
        "from maix import camera, image; "
        "cam = camera.Camera(320, 240); "
        "cam.read().save('/tmp/auto_vison_probe.jpg')"
    )
    cmd = f'python -c "{script}"'
    code, _, err = ssh_exec(alias, cmd, timeout=15)
    if code != 0:
        print(f"[err] MaixPy 抓帧失败: {err}", file=sys.stderr)
        return 1
    if ssh_download(alias, "/tmp/auto_vison_probe.jpg", output):
        print(f"[ok] 已保存 {output}")
        return 0
    return 1


# ---------- K230 CanMV：引导手动验证 ----------
def probe_k230(alias: str, output: str) -> int:
    """K230 默认走 CanMV-MicroPython，REPL 内交互。这里只给出指引。"""
    print("[k230] CanMV 摄像头自检步骤（手动执行）：")
    print("  1. 用 USB-C 连接板子，开 MaixVision / CanMV IDE")
    print("  2. 在 REPL 输入：")
    print("     ```python")
    print("     from media.camera import *")
    print("     sensor.reset()")
    print("     sensor.set_framesize(width=640, height=480)")
    print("     sensor.run()")
    print("     img = sensor.snapshot()")
    print("     img.save('/sdcard/probe.jpg')")
    print("     ```")
    print("  3. 在 MaixVision IDE 的图像窗口能看到画面 = 成功")
    print(f"  4. 也可以用 SSH 把 /sdcard/probe.jpg 拉到本地 {output}")
    print()
    # 检查 SSH 是否能用，若能就拉文件
    code, out, _ = ssh_exec(alias, "ls /sdcard/probe.jpg 2>/dev/null", timeout=5)
    if code == 0 and "probe.jpg" in out:
        if ssh_download(alias, "/sdcard/probe.jpg", output):
            print(f"[ok] 拉到 {output}")
            return 0
    return 0


# ---------- 主入口 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--target", required=True,
                    choices=["k230", "maixcam", "maixcam2", "rk3588", "jetson"])
    ap.add_argument("--csi", action="store_true", help="(jetson) 用 MIPI-CSI 而非 UVC")
    ap.add_argument("--output", default="probe.jpg")
    args = ap.parse_args()

    if args.target == "k230":
        return probe_k230(args.alias, args.output)
    if args.target in ("maixcam", "maixcam2"):
        return probe_maixcam(args.alias, args.output)
    if args.target == "jetson" and args.csi:
        return probe_jetson_csi(args.alias, args.output)
    return probe_uvc_v4l2(args.alias, args.output)


if __name__ == "__main__":
    sys.exit(main())
