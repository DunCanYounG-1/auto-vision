#!/usr/bin/env python3
"""platform detect: 探测目标 AI 视觉板，并把结果注册到 ssh-skill。

设计原则：
- 所有 SSH 操作走 ssh-skill（~/.claude/skills/ssh-skill/scripts/*.py），不直连
- 仅在"首次注册前"用 paramiko 跑一次轻量探测，确认平台类型
- 探测成功后调 ssh_config_manager_v3.py create 写 ~/.ssh/config

用法:
    # 模式 1：扫描本机和串口
    python detect.py

    # 模式 2：远程板子，首次注册
    python detect.py --host 192.168.1.20 --user root --password root --alias maixcam2-lab

    # 模式 3：已注册的别名，仅查平台类型
    python detect.py --alias rk3588-prod

输出: target 标识 (k230 / maixcam / maixcam2 / rk3588 / jetson)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


SSH_SKILL_DIR = Path(os.path.expanduser("~/.claude/skills/ssh-skill/scripts"))


def ssh_execute_by_alias(alias: str, cmd: str, timeout: int = 5) -> dict:
    """通过 ssh-skill 别名执行命令。返回 dict 含 success/stdout/stderr"""
    script = SSH_SKILL_DIR / "ssh_execute.py"
    if not script.exists():
        return {"success": False, "error": "ssh-skill 未安装"}
    try:
        r = subprocess.run(
            ["python", str(script), alias, cmd, "--timeout", str(timeout)],
            capture_output=True, text=True, timeout=timeout + 10,
        )
        try:
            return json.loads(r.stdout)
        except json.JSONDecodeError:
            return {"success": False, "error": r.stdout + r.stderr}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout"}


def ssh_register_alias(alias: str, host: str, user: str, password: str = None,
                       key: str = None, tags: list = None, description: str = "") -> bool:
    """调 ssh-skill 注册别名（写 ~/.ssh/config）"""
    script = SSH_SKILL_DIR / "ssh_config_manager_v3.py"
    if not script.exists():
        print("[warn] ssh-skill 未装，跳过别名注册。请装 ssh-skill 后重试", file=sys.stderr)
        return False
    args = ["python", str(script), "create",
            "--alias", alias, "--host", host, "--user", user]
    if key:
        args += ["--key", key]
    # 注：ssh-skill v3 create 不直接支持 password 参数，需要 update
    if tags:
        args += ["--tags"] + list(tags)
    if description:
        args += ["--description", description]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[warn] ssh-skill 注册失败: {r.stderr}", file=sys.stderr)
        return False
    print(f"[ok] 已注册 ssh-skill 别名 {alias}@{host}")
    # 密码通过 update 写入
    if password and not key:
        subprocess.run(
            ["python", str(script), "update", alias, "--password", password],
            capture_output=True, text=True,
        )
    return True


# ---------- 本机 Jetson 探测 ----------
def detect_local_jetson() -> str | None:
    """返回归一化平台名（下游 adapter/policy 认得）.
    R36+ → jetson_orin_nano_super；老板（R32/R35）也归到此键，但打 warning"""
    p = Path("/etc/nv_tegra_release")
    if p.exists():
        text = p.read_text(errors="ignore")
        if "R36" not in text:
            print("[warn] 老 Jetson (R32/R35)，部分 adapter 功能可能受限",
                  file=sys.stderr, flush=True)
        return "jetson_orin_nano_super"
    return None


# ---------- 串口探测（K230）----------
def list_serial_ports() -> list:
    try:
        import serial.tools.list_ports
    except ImportError:
        return []
    return [p.device for p in serial.tools.list_ports.comports()]


def probe_serial(port: str, baud: int = 115200) -> str | None:
    try:
        import serial
    except ImportError:
        return None
    try:
        with serial.Serial(port, baud, timeout=2) as s:
            s.write(b"\r\n")
            s.flush()
            out = s.read(512).decode(errors="ignore")
            if "CanMV" in out or "K230" in out:
                return "k230"
            if "MaixPy" in out:
                return "maixcam"
    except Exception:
        pass
    return None


# ---------- SSH 探测（一次性，注册前用）----------
def probe_ssh_once(host: str, user: str, password: str = None, key: str = None) -> dict:
    """首次探测：用 paramiko 跑几条 cat 命令判断平台。注册后不再走这里。"""
    try:
        import paramiko
    except ImportError:
        return {"target": "unknown", "reason": "pip install paramiko"}
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        if key:
            client.connect(host, username=user, key_filename=key, timeout=5)
        else:
            client.connect(host, username=user, password=password, timeout=5)
    except Exception as e:
        return {"target": "unknown", "reason": f"ssh fail: {e}"}
    cmd = ("cat /etc/nv_tegra_release 2>/dev/null; echo ---; "
           "cat /sys/kernel/debug/rknpu/version 2>/dev/null; echo ---; "
           "cat /etc/maix_version 2>/dev/null; echo ---; "
           "cat /etc/kendryte_version 2>/dev/null; echo ---; "
           "uname -a")
    _, o, _ = client.exec_command(cmd, timeout=5)
    blob = o.read().decode(errors="ignore").lower()
    client.close()
    target = "unknown"
    if "tegra" in blob or "jetpack" in blob or "r36" in blob:
        target = "jetson_orin_nano_super"
    elif "rk3588" in blob or "rknpu" in blob:
        target = "rk3588"
    elif "rk3576" in blob:
        target = "rk3576"
    elif "maix" in blob:
        target = "maixcam2" if ("ax620" in blob or "axera" in blob) else "maixcam"
    elif "kendryte" in blob or "k230" in blob:
        target = "k230"
    return {"target": target, "blob": blob[:200]}


# ---------- 已注册别名：走 ssh-skill 查 ----------
def probe_by_alias(alias: str) -> str:
    cmd = ("cat /etc/nv_tegra_release 2>/dev/null; "
           "cat /sys/kernel/debug/rknpu/version 2>/dev/null; "
           "cat /etc/maix_version 2>/dev/null; "
           "cat /etc/kendryte_version 2>/dev/null")
    r = ssh_execute_by_alias(alias, cmd, timeout=5)
    blob = (r.get("stdout", "") + r.get("stderr", "")).lower()
    if "tegra" in blob:
        return "jetson_orin_nano_super"
    if "rk3588" in blob or "rknpu" in blob:
        return "rk3588"
    if "rk3576" in blob:
        return "rk3576"
    if "maix" in blob:
        return "maixcam2" if ("ax620" in blob or "axera" in blob) else "maixcam"
    if "kendryte" in blob or "k230" in blob:
        return "k230"
    return "unknown"


# ---------- 主入口 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", help="已注册的 ssh-skill 别名（最快）")
    ap.add_argument("--host", help="IP，首次注册时用")
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--register-as", help="探测成功后自动注册到 ssh-skill 的别名")
    ap.add_argument("--serial", help="串口（K230 探测）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    result = {"target": "unknown", "methods_tried": []}

    if args.alias:
        result["methods_tried"].append("ssh-skill alias")
        result["target"] = probe_by_alias(args.alias)
        result["alias"] = args.alias
    elif args.host:
        result["methods_tried"].append("ssh probe (one-shot)")
        r = probe_ssh_once(args.host, args.user, args.password, args.key)
        result.update(r)
        # 自动注册
        if args.register_as and result["target"] != "unknown":
            tags = [result["target"], "ai-vision-board"]
            desc = f"AI vision board ({result['target']}) auto-detected"
            ok = ssh_register_alias(args.register_as, args.host, args.user,
                                    args.password, args.key, tags, desc)
            if ok:
                result["alias"] = args.register_as
                result["registered"] = True
    elif args.serial:
        result["methods_tried"].append("serial")
        t = probe_serial(args.serial)
        if t:
            result["target"] = t
            result["serial_port"] = args.serial
    else:
        # 全扫
        local = detect_local_jetson()
        if local:
            result["methods_tried"].append("local_tegra")
            result["target"] = local
        if result["target"] == "unknown":
            ports = list_serial_ports()
            result["methods_tried"].append(f"serial_scan({len(ports)})")
            for p in ports:
                t = probe_serial(p)
                if t:
                    result["target"] = t
                    result["serial_port"] = p
                    break

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result["target"])
        if "alias" in result:
            print(f"# alias: {result['alias']}", file=sys.stderr)
    return 0 if result["target"] != "unknown" else 1


if __name__ == "__main__":
    sys.exit(main())
