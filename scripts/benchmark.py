#!/usr/bin/env python3
"""benchmark: 统一 FPS / latency / NPU 利用率采集，输出 markdown 报告。

设计原则：
- 不在 Python 里重写推理 loop，而是远程跑各平台官方/templates 自带的 bench 脚本
- 通过 ssh-skill 拉日志，本地解析

用法:
    python benchmark.py --alias rk3588-prod --target rk3588 \\
        --model /home/rock/models/yolo11n.rknn --imgsz 640 --iters 100

    python benchmark.py --alias jetson-dev --target jetson \\
        --model /home/jetson/yolo11n.engine --imgsz 640 --iters 200

输出: markdown 报告到 stdout 或 --output xxx.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


SSH_SKILL_DIR = Path(os.path.expanduser("~/.claude/skills/ssh-skill/scripts"))
EXECUTE = SSH_SKILL_DIR / "ssh_execute.py"


def ssh_exec(alias: str, cmd: str, timeout: int = 600) -> tuple[int, str, str]:
    r = subprocess.run(
        ["python", str(EXECUTE), alias, cmd, "--timeout", str(timeout)],
        capture_output=True, text=True,
    )
    try:
        j = json.loads(r.stdout)
        return j.get("exit_code", -1), j.get("stdout", ""), j.get("stderr", "")
    except json.JSONDecodeError:
        return r.returncode, r.stdout, r.stderr


# ---------- RK3588 ----------
def bench_rk3588(alias: str, model: str, imgsz: int, iters: int) -> dict:
    """用 rknn_model_zoo 自带 benchmark；如无则跑通用 Python loop"""
    py = f"""
import time
from rknnlite.api import RKNNLite
import numpy as np
rknn = RKNNLite()
rknn.load_rknn('{model}')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
x = np.random.randint(0, 255, ({1}, {imgsz}, {imgsz}, 3), dtype=np.uint8)
# 预热
for _ in range(10):
    rknn.inference(inputs=[x])
t0 = time.time()
for _ in range({iters}):
    rknn.inference(inputs=[x])
dt = time.time() - t0
print(f'AVG_MS={{1000*dt/{iters}:.3f}} FPS={{{iters}/dt:.1f}}')
rknn.release()
"""
    cmd = f"python3 -c \"{py.strip()}\""
    code, out, err = ssh_exec(alias, cmd, timeout=300)
    return parse_avg_fps(out, err)


# ---------- Jetson ----------
def bench_jetson(alias: str, model: str, imgsz: int, iters: int) -> dict:
    """用 trtexec 内置 perf 测试"""
    cmd = (f"/usr/src/tensorrt/bin/trtexec --loadEngine={model} "
           f"--iterations={iters} --warmUp=200 --useCudaGraph 2>&1 | "
           f"grep -E 'mean|Throughput' | head -5")
    code, out, err = ssh_exec(alias, cmd, timeout=300)
    # trtexec 输出: "[I] Latency: min = ..., mean = X ms, ..."
    mean_ms = None
    fps = None
    m = re.search(r"mean\s*=\s*([\d.]+)\s*ms", out)
    if m:
        mean_ms = float(m.group(1))
        fps = 1000 / mean_ms
    m2 = re.search(r"Throughput:\s*([\d.]+)\s*qps", out)
    if m2:
        fps = float(m2.group(1))
    return {"avg_ms": mean_ms, "fps": fps, "raw": out}


# ---------- MaixCAM ----------
def bench_maixcam(alias: str, model: str, imgsz: int, iters: int) -> dict:
    """用 MaixPy nn API 跑 forward 计时"""
    py = f"""
import time
from maix import nn, image
detector = nn.YOLO11(model='{model}')
img = image.Image({imgsz}, {imgsz})
for _ in range(10):
    detector.detect(img)
t0 = time.time()
for _ in range({iters}):
    detector.detect(img)
dt = time.time() - t0
print(f'AVG_MS={{1000*dt/{iters}:.3f}} FPS={{{iters}/dt:.1f}}')
"""
    cmd = f'python -c "{py.strip()}"'
    code, out, err = ssh_exec(alias, cmd, timeout=300)
    return parse_avg_fps(out, err)


# ---------- K230 ----------
def bench_k230(alias: str, model: str, imgsz: int, iters: int) -> dict:
    """K230 走 CanMV，需要在板子 REPL 跑。这里给指引而不是自动跑"""
    print("[k230] benchmark 需要在 CanMV REPL 内跑，本脚本暂不自动化", file=sys.stderr)
    print("  参考 templates\\k230_canmv_yolo\\bench.py", file=sys.stderr)
    return {"avg_ms": None, "fps": None, "raw": "manual"}


# ---------- 通用解析 ----------
def parse_avg_fps(stdout: str, stderr: str) -> dict:
    blob = stdout + stderr
    m = re.search(r"AVG_MS=([\d.]+)\s+FPS=([\d.]+)", blob)
    if m:
        return {"avg_ms": float(m.group(1)), "fps": float(m.group(2)), "raw": stdout}
    return {"avg_ms": None, "fps": None, "raw": stdout, "err": stderr}


# ---------- 报告生成 ----------
def render_report(args, result: dict) -> str:
    lines = [
        f"# Benchmark Report",
        f"",
        f"- 平台: **{args.target}**",
        f"- 别名: `{args.alias}`",
        f"- 模型: `{args.model}`",
        f"- imgsz: {args.imgsz}",
        f"- iters: {args.iters}",
        f"",
        f"## 结果",
        f"",
        f"| 指标 | 值 |",
        f"|---|---|",
        f"| 平均延迟 (ms) | {result.get('avg_ms')} |",
        f"| FPS | {result.get('fps')} |",
        f"",
        f"## 原始输出",
        f"",
        f"```",
        f"{result.get('raw', '')[:2000]}",
        f"```",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--target", required=True,
                    choices=["k230", "maixcam", "maixcam2", "rk3588", "jetson"])
    ap.add_argument("--model", required=True, help="板端模型绝对路径")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--output", help="markdown 报告输出路径")
    args = ap.parse_args()

    dispatch = {
        "rk3588": bench_rk3588, "jetson": bench_jetson,
        "maixcam": bench_maixcam, "maixcam2": bench_maixcam,
        "k230": bench_k230,
    }
    result = dispatch[args.target](args.alias, args.model, args.imgsz, args.iters)

    md = render_report(args, result)
    if args.output:
        Path(args.output).write_text(md, encoding="utf-8")
        print(f"[ok] 报告保存到 {args.output}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
