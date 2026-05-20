#!/usr/bin/env python3
"""transport: 统一的板端通信抽象层.

为什么需要：
- ssh-skill 不能解决所有场景：K230 经常只有 USB 串口，无网络
- MaixCAM 量产烧录走 USB ADB / 串口
- 早期开发常常用 SD 卡 / U 盘"冷"部署
- Jetson / RK3588 才是标配 SSH

提供 4 种 transport，统一接口：
    - SSHTransport      (via ssh-skill alias)
    - SerialTransport   (USB-Serial REPL, K230 CanMV / MaixPy 都有)
    - SDCardTransport   (本地挂载 SD 卡盘符)
    - ADBTransport      (Android-style USB ADB, MaixCAM2 备选)

CLI 用法：
    python transport.py upload --via ssh --alias rk3588-lab local.bin /remote/path
    python transport.py upload --via serial --port COM5 local.bin /sdcard/x.bin
    python transport.py upload --via sdcard --mount E:\\ local.bin /yolo/x.bin
    python transport.py exec   --via ssh --alias rk3588-lab "ls /home"
    python transport.py exec   --via serial --port COM5 "import os; print(os.listdir('/sdcard'))"

API 用法：
    from transport import make_transport
    t = make_transport(via="ssh", alias="rk3588-lab")
    t.upload("local.bin", "/remote/path")
    out = t.exec("ls /home")
"""

from __future__ import annotations

import argparse
import abc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


SSH_SKILL_DIR = Path(os.path.expanduser("~/.claude/skills/ssh-skill/scripts"))


# ============== 抽象接口 ==============
class Transport(abc.ABC):
    @abc.abstractmethod
    def exec(self, cmd: str, timeout: int = 30) -> tuple[int, str, str]:
        """返回 (exit_code, stdout, stderr)"""

    @abc.abstractmethod
    def upload(self, local: str, remote: str, recursive: bool = False) -> bool:
        """本地 → 远端"""

    @abc.abstractmethod
    def download(self, remote: str, local: str) -> bool:
        """远端 → 本地"""

    def close(self):
        """可选：释放资源"""


# ============== SSH (走 ssh-skill) ==============
class SSHTransport(Transport):
    def __init__(self, alias: str):
        if not (SSH_SKILL_DIR / "ssh_execute.py").exists():
            raise RuntimeError(f"ssh-skill 未安装: {SSH_SKILL_DIR}")
        self.alias = alias

    def exec(self, cmd: str, timeout: int = 30):
        r = subprocess.run(
            ["python", str(SSH_SKILL_DIR / "ssh_execute.py"),
             self.alias, cmd, "--timeout", str(timeout)],
            capture_output=True, text=True,
        )
        try:
            j = json.loads(r.stdout)
            return j.get("exit_code", -1), j.get("stdout", ""), j.get("stderr", "")
        except json.JSONDecodeError:
            return r.returncode, r.stdout, r.stderr

    def upload(self, local: str, remote: str, recursive: bool = False):
        env = os.environ.copy()
        env["MSYS_NO_PATHCONV"] = "1"
        args = ["python", str(SSH_SKILL_DIR / "ssh_upload.py"),
                self.alias, local, remote, "--resume"]
        if recursive:
            args.append("--recursive")
        return subprocess.run(args, env=env).returncode == 0

    def download(self, remote: str, local: str):
        env = os.environ.copy()
        env["MSYS_NO_PATHCONV"] = "1"
        args = ["python", str(SSH_SKILL_DIR / "ssh_download.py"),
                self.alias, remote, local]
        return subprocess.run(args, env=env).returncode == 0


# ============== Serial (CanMV / MaixPy REPL) ==============
class SerialTransport(Transport):
    """USB 串口 REPL（K230 CanMV / MaixPy）.
    通过粘贴模式发送 Python 命令并读取回显。
    upload 用 base64 编码后通过 REPL 写文件（慢但通用）.
    """

    def __init__(self, port: str, baud: int = 115200, repl: str = "auto"):
        try:
            import serial
        except ImportError:
            raise RuntimeError("pip install pyserial")
        self.port = port
        self.baud = baud
        self.serial = serial.Serial(port, baud, timeout=2)
        self.repl = repl   # canmv / maixpy / auto
        time.sleep(0.5)
        self._enter_paste_mode()

    def _enter_paste_mode(self):
        """Ctrl+E = paste mode in MicroPython REPL"""
        self.serial.write(b"\r\x03\x03")   # 中断当前
        time.sleep(0.2)
        self.serial.read_all()

    def exec(self, cmd: str, timeout: int = 30):
        # 简单的发送-读取，假设是 Python 单行
        self.serial.reset_input_buffer()
        self.serial.write(cmd.encode() + b"\r\n")
        self.serial.flush()
        deadline = time.time() + timeout
        out = b""
        while time.time() < deadline:
            chunk = self.serial.read(self.serial.in_waiting or 1)
            out += chunk
            if b">>> " in out[-10:]:
                break
        text = out.decode(errors="ignore")
        return 0, text, ""

    def upload(self, local: str, remote: str, recursive: bool = False):
        if recursive:
            print("[warn] serial 不支持目录递归上传", file=sys.stderr)
            return False
        import base64
        data = Path(local).read_bytes()
        b64 = base64.b64encode(data).decode()
        # 分块写（每次 1KB，REPL buffer 通常小）
        chunk = 1024
        # 创建并清空目标文件
        self.exec(f"f = open('{remote}', 'wb'); f.close()", timeout=5)
        for i in range(0, len(b64), chunk):
            piece = b64[i:i + chunk]
            self.exec(
                f"import binascii; "
                f"f=open('{remote}','ab'); "
                f"f.write(binascii.a2b_base64('{piece}')); "
                f"f.close()",
                timeout=15,
            )
        return True

    def download(self, remote: str, local: str):
        """读取远端文件到本地，慢但通用"""
        # 用 base64 读出
        self.serial.reset_input_buffer()
        cmd = (f"import binascii; f=open('{remote}','rb'); "
               f"print(binascii.b2a_base64(f.read())); f.close()")
        code, out, _ = self.exec(cmd, timeout=60)
        # 找到 base64 行
        import base64, re
        m = re.search(rb"b'([A-Za-z0-9+/=]+)\\n'", out.encode())
        if not m:
            return False
        Path(local).write_bytes(base64.b64decode(m.group(1)))
        return True

    def close(self):
        try:
            self.serial.close()
        except Exception:
            pass


# ============== SD 卡 / U 盘 ==============
class SDCardTransport(Transport):
    """本地挂载 SD 卡盘符（Windows: E:\\，Linux: /media/user/SDCARD）.
    "上传" = 复制到 SD 卡，"执行" = 无意义（板子重启后自己跑）.
    """

    def __init__(self, mount: str):
        self.mount = Path(mount)
        if not self.mount.exists():
            raise RuntimeError(f"SD 卡挂载点 {mount} 不存在")

    def exec(self, cmd: str, timeout: int = 30):
        return 1, "", "SDCardTransport.exec 不支持，请重启板子后查看 SD 卡日志"

    def upload(self, local: str, remote: str, recursive: bool = False):
        """remote 视为 SD 卡内的相对路径"""
        dst = self.mount / remote.lstrip("/\\")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(local).is_dir() and recursive:
            shutil.copytree(local, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(local, dst)
        return True

    def download(self, remote: str, local: str):
        src = self.mount / remote.lstrip("/\\")
        if src.is_dir():
            shutil.copytree(src, local, dirs_exist_ok=True)
        else:
            shutil.copy2(src, local)
        return True


# ============== ADB（备选，MaixCAM2 / 部分 RK 镜像）==============
class ADBTransport(Transport):
    def __init__(self, serial_no: str = None):
        if not shutil.which("adb"):
            raise RuntimeError("装 adb: https://developer.android.com/studio/releases/platform-tools")
        self.serial_no = serial_no
        self._prefix = (["adb", "-s", serial_no] if serial_no else ["adb"])

    def exec(self, cmd: str, timeout: int = 30):
        r = subprocess.run(self._prefix + ["shell", cmd],
                           capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr

    def upload(self, local: str, remote: str, recursive: bool = False):
        r = subprocess.run(self._prefix + ["push", local, remote])
        return r.returncode == 0

    def download(self, remote: str, local: str):
        r = subprocess.run(self._prefix + ["pull", remote, local])
        return r.returncode == 0


# ============== 工厂 ==============
def make_transport(via: str, **kw) -> Transport:
    via = via.lower()
    if via == "ssh":
        return SSHTransport(alias=kw["alias"])
    if via == "serial":
        return SerialTransport(port=kw["port"], baud=kw.get("baud", 115200),
                               repl=kw.get("repl", "auto"))
    if via == "sdcard":
        return SDCardTransport(mount=kw["mount"])
    if via == "adb":
        return ADBTransport(serial_no=kw.get("serial_no"))
    raise ValueError(f"unknown transport: {via}")


# 平台默认 transport 推荐
PLATFORM_DEFAULTS = {
    "k230":     ["serial", "sdcard"],          # K230 优先 USB 串口
    "maixcam":  ["ssh", "serial"],             # MaixCAM 有 SSH 也有 REPL
    "maixcam2": ["ssh", "adb"],
    "rk3588":   ["ssh"],
    "jetson":   ["ssh"],
}


# ============== CLI ==============
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--via", required=True, choices=["ssh", "serial", "sdcard", "adb"])
    common.add_argument("--alias", help="(ssh) ssh-skill 别名")
    common.add_argument("--port", help="(serial) /dev/ttyUSB0 或 COM5")
    common.add_argument("--baud", type=int, default=115200)
    common.add_argument("--mount", help="(sdcard) E:\\ 或 /media/user/SDCARD")
    common.add_argument("--adb-serial", help="(adb) adb -s 序列号")

    pe = sub.add_parser("exec", parents=[common])
    pe.add_argument("cmd")
    pe.add_argument("--timeout", type=int, default=30)

    pu = sub.add_parser("upload", parents=[common])
    pu.add_argument("local")
    pu.add_argument("remote")
    pu.add_argument("--recursive", action="store_true")

    pd = sub.add_parser("download", parents=[common])
    pd.add_argument("remote")
    pd.add_argument("local")

    args = ap.parse_args()
    kw = {}
    if args.alias: kw["alias"] = args.alias
    if args.port:  kw["port"] = args.port
    if args.baud:  kw["baud"] = args.baud
    if args.mount: kw["mount"] = args.mount
    if args.adb_serial: kw["serial_no"] = args.adb_serial

    t = make_transport(args.via, **kw)
    try:
        if args.action == "exec":
            code, out, err = t.exec(args.cmd, timeout=args.timeout)
            print(out)
            if err: print(err, file=sys.stderr)
            return code
        elif args.action == "upload":
            ok = t.upload(args.local, args.remote, recursive=args.recursive)
            print(f"upload {'ok' if ok else 'fail'}: {args.local} -> {args.remote}")
            return 0 if ok else 1
        elif args.action == "download":
            ok = t.download(args.remote, args.local)
            print(f"download {'ok' if ok else 'fail'}: {args.remote} -> {args.local}")
            return 0 if ok else 1
    finally:
        t.close()


if __name__ == "__main__":
    sys.exit(main())
