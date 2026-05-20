#!/usr/bin/env python3
"""env_check: 校验 PC 端转换环境与目标平台 SDK 版本是否齐全且兼容。

用法:
    python env_check.py --target k230
    python env_check.py --target rk3588
    python env_check.py --target maixcam
    python env_check.py --target maixcam2
    python env_check.py --target jetson
    python env_check.py --target all

退出码:
    0 = 所有必需依赖就绪
    1 = 缺关键依赖（会打印安装命令）
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Windows GBK 终端 → UTF-8（避免中文乱码）
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
NC = "\033[0m"


def chk_env_hint():
    """提示当前是否在推荐 conda env (yolo_env)"""
    pyver = sys.version.split()[0]
    expected = "envs\\yolo_env"
    if expected.lower() in sys.executable.lower():
        print(f"  {GREEN}[env]{NC} 当前 = conda yolo_env (Python {pyver}) — 推荐")
    else:
        print(f"  {YELLOW}[env]{NC} 当前 Python: {sys.executable} ({pyver})")
        print(f"         推荐: conda activate yolo_env")


def chk_module(name: str, install: str, optional: bool = False) -> bool:
    try:
        m = importlib.import_module(name)
        ver = getattr(m, "__version__", "?")
        print(f"  {GREEN}OK{NC}  {name:25s} {ver}")
        return True
    except ImportError:
        tag = f"{YELLOW}WARN{NC}" if optional else f"{RED}MISS{NC}"
        print(f"  {tag} {name:25s} → {install}")
        return optional


def chk_binary(name: str, install: str, optional: bool = False) -> bool:
    p = shutil.which(name)
    if p:
        try:
            ver = subprocess.run(
                [name, "--version"], capture_output=True, text=True, timeout=3
            ).stdout.strip().split("\n")[0]
        except Exception:
            ver = "?"
        print(f"  {GREEN}OK{NC}  {name:25s} {ver}  ({p})")
        return True
    tag = f"{YELLOW}WARN{NC}" if optional else f"{RED}MISS{NC}"
    print(f"  {tag} {name:25s} → {install}")
    return optional


# ---------- 共通基础 ----------
def chk_common() -> bool:
    print(f"\n=== 共通基础 ===")
    ok = True
    ok &= chk_module("torch", "pip install torch")
    ok &= chk_module("onnx", "pip install onnx")
    ok &= chk_module("onnxsim", "pip install onnxsim")
    ok &= chk_module("onnxruntime", "pip install onnxruntime", optional=True)
    ok &= chk_module("ultralytics", "pip install ultralytics")
    ok &= chk_module("cv2", "pip install opencv-python")
    ok &= chk_module("paramiko", "pip install paramiko", optional=True)
    return ok


# ---------- K230 ----------
def chk_k230() -> bool:
    print(f"\n=== K230 / nncase ===")
    ok = chk_module("nncase", "pip install nncase==2.10.0  # 见 references\\version_matrix.md 1.3")
    try:
        import nncase  # noqa
        # 探测 nncase-kpu 是否同时装好
        try:
            import nncase_kpu  # noqa
            print(f"  {GREEN}OK{NC}  nncase_kpu                installed")
        except ImportError:
            print(f"  {RED}MISS{NC} nncase_kpu                → 从 https://github.com/kendryte/nncase/releases 下 wheel")
            ok = False
    except ImportError:
        pass
    # dotnet-7 是 nncase 运行的硬依赖
    ok_dotnet = chk_binary("dotnet", "sudo apt install dotnet-sdk-7.0 (Linux) / winget install Microsoft.DotNet.SDK.7 (Windows)")
    return ok and ok_dotnet


# ---------- MaixCAM (cvimodel) ----------
def chk_maixcam() -> bool:
    print(f"\n=== MaixCAM / tpu-mlir ===")
    # tpu-mlir 推荐 Docker 用
    ok = chk_binary("docker", "https://docs.docker.com/get-docker/")
    print(f"  i  tpu-mlir 走 Docker: docker pull sophgo/tpuc_dev:v3.2")
    print(f"  i  MaixHub 在线转换更省事: https://maixhub.com/model/convert")
    return ok


# ---------- MaixCAM2 (axmodel) ----------
def chk_maixcam2() -> bool:
    print(f"\n=== MaixCAM2 / pulsar2 ===")
    ok = chk_binary("docker", "https://docs.docker.com/get-docker/")
    print(f"  i  pulsar2 走 Docker: docker pull pulsar2:3.0")
    print(f"  i  MaixHub 在线转换更省事: https://maixhub.com/model/convert")
    return ok


# ---------- RK3588 ----------
def chk_rk3588() -> bool:
    print(f"\n=== RK3588 / rknn-toolkit2 ===")
    ok = True
    try:
        from rknn.api import RKNN  # type: ignore
        print(f"  {GREEN}OK{NC}  rknn-toolkit2             (Python API 可用)")
    except ImportError:
        print(f"  {RED}MISS{NC} rknn-toolkit2             → git clone https://github.com/airockchip/rknn-toolkit2 && pip install rknn-toolkit2/packages/rknn_toolkit2-*-cp310-*.whl")
        ok = False
    # 平台校验
    if sys.platform.startswith("win"):
        print(f"  {YELLOW}WARN{NC} 注意: rknn-toolkit2 转换仅支持 x86 Linux！Windows/Mac 不能转换。")
        print(f"        建议用 WSL2 Ubuntu 22.04 或 Docker (rockchip/rknn-toolkit2)")
        ok = False
    return ok


# ---------- Jetson Orin Nano Super ----------
def chk_jetson() -> bool:
    print(f"\n=== Jetson Orin Nano Super ===")
    ok = True
    p = Path("/etc/nv_tegra_release")
    if not p.exists():
        print(f"  {YELLOW}WARN{NC} 当前不在 Jetson 板上（缺 /etc/nv_tegra_release）")
        print(f"        如需 cross-build 可用 jetson-containers")
        return False
    text = p.read_text(errors="ignore")
    print(f"  {GREEN}OK{NC}  L4T: {text.split(chr(10))[0]}")
    try:
        import tensorrt
        print(f"  {GREEN}OK{NC}  tensorrt                  {tensorrt.__version__}")
    except ImportError:
        print(f"  {RED}MISS{NC} tensorrt                  → 装 JetPack 6.x 自带")
        ok = False
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            print(f"  {GREEN}OK{NC}  torch.cuda                {torch.__version__} (CUDA={torch.version.cuda})")
        else:
            print(f"  {RED}MISS{NC} torch.cuda                False → 装 NVIDIA Jetson 专用 PyTorch wheel")
            ok = False
    except ImportError:
        print(f"  {RED}MISS{NC} torch                     → 参考 jetson-containers")
        ok = False
    chk_binary("trtexec", "在 /usr/src/tensorrt/bin/trtexec 或 sudo apt install tensorrt", optional=True)
    chk_binary("jtop", "sudo pip3 install -U jetson-stats", optional=True)
    return ok


# ---------- 主入口 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True,
                    choices=["k230", "maixcam", "maixcam2", "rk3588", "jetson", "all"])
    args = ap.parse_args()

    print(f"\n=== 环境提示 ===")
    chk_env_hint()

    all_ok = True
    all_ok &= chk_common()
    if args.target in ("k230", "all"):
        all_ok &= chk_k230()
    if args.target in ("maixcam", "all"):
        all_ok &= chk_maixcam()
    if args.target in ("maixcam2", "all"):
        all_ok &= chk_maixcam2()
    if args.target in ("rk3588", "all"):
        all_ok &= chk_rk3588()
    if args.target in ("jetson", "all"):
        all_ok &= chk_jetson()

    print()
    if all_ok:
        print(f"{GREEN}=== 环境检查通过 ==={NC}")
        return 0
    else:
        print(f"{RED}=== 有缺失依赖，按上面提示安装 ==={NC}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
