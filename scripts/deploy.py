#!/usr/bin/env python3
"""deploy: 把模型 + 推理脚本部署到目标板. 通过 transport 抽象支持 SSH / Serial / SDCard / ADB.

K230 默认 via=serial 或 sdcard（很多 K230 板没网络）
MaixCAM/RK3588/Jetson 默认 via=ssh（走 ssh-skill 别名）

用法:
    # SSH (最常见)
    python deploy.py --via ssh --alias rk3588-prod --model yolo11n.rknn --remote /home/rock/

    # SD 卡（K230 烧 SD 卡场景）
    python deploy.py --via sdcard --mount E:\\ --src templates\\k230_canmv_yolo\\ --remote /

    # 串口（K230 通过 REPL 推 kmodel - 慢但通用）
    python deploy.py --via serial --port COM5 --model yolo11n.kmodel --remote /sdcard/

    # SSH 部署 + 立即跑
    python deploy.py --via ssh --alias jetson-dev --src templates\\jetson_yolo\\ \\
        --remote /home/jetson/yolo/ --run "python3 /home/jetson/yolo/main.py"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from transport import make_transport  # noqa


def main():
    ap = argparse.ArgumentParser()
    # transport 选项
    ap.add_argument("--via", default="ssh", choices=["ssh", "serial", "sdcard", "adb"])
    ap.add_argument("--alias", help="(ssh) ssh-skill 别名")
    ap.add_argument("--port", help="(serial) /dev/ttyUSB0 或 COM5")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--mount", help="(sdcard) E:\\ 或 /media/user/SDCARD")
    ap.add_argument("--adb-serial", help="(adb) adb -s 序列号")
    # deploy 选项
    ap.add_argument("--model", help="单文件部署")
    ap.add_argument("--src", help="目录部署")
    ap.add_argument("--remote", required=True)
    ap.add_argument("--run", help="部署后远端执行的命令")
    ap.add_argument("--check", action="store_true", help="部署前后跑健康检查")
    args = ap.parse_args()

    kw = {}
    if args.alias: kw["alias"] = args.alias
    if args.port:  kw["port"] = args.port
    if args.baud:  kw["baud"] = args.baud
    if args.mount: kw["mount"] = args.mount
    if args.adb_serial: kw["serial_no"] = args.adb_serial

    try:
        t = make_transport(args.via, **kw)
    except Exception as e:
        print(f"[fatal] transport 构造失败: {e}", file=sys.stderr)
        return 2

    try:
        # 健康检查（仅 ssh/adb/serial 有意义）
        if args.check and args.via != "sdcard":
            code, out, err = t.exec("uname -a 2>/dev/null || echo no_uname", timeout=10)
            print(f"[health] code={code} out={out[:200]}")

        remote = args.remote.rstrip("/")
        if args.via in ("ssh", "adb"):
            t.exec(f"mkdir -p '{remote}'", timeout=5)

        if args.model:
            print(f"[upload] {args.model} -> {remote}/")
            if not t.upload(args.model, remote + "/", recursive=False):
                print("[fatal] 上传失败", file=sys.stderr)
                return 1
        elif args.src:
            print(f"[upload] {args.src} -> {remote} (recursive)")
            if not t.upload(args.src, remote, recursive=True):
                print("[fatal] 上传失败", file=sys.stderr)
                return 1
        else:
            print("[fatal] 必须给 --model 或 --src", file=sys.stderr)
            return 1

        print(f"[ok] via={args.via} -> {remote}")

        if args.run:
            if args.via == "sdcard":
                print("[skip] SD 卡 transport 不支持 exec，请手动重启板子")
            else:
                print(f"[run] {args.run}")
                code, out, err = t.exec(args.run, timeout=600)
                if out: print(out)
                if err: print(err, file=sys.stderr)
                return code
        return 0
    finally:
        t.close()


if __name__ == "__main__":
    sys.exit(main())
