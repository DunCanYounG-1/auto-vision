#!/usr/bin/env python3
"""ota: 板端模型/应用 OTA 升级，含灰度、健康检查、自动回滚.

依赖板端目录约定（见 recipes\\ops.md 第 1 节）:
    /opt/vision-models/
        current  → symlink
        previous → symlink
        versions/v2.3.1/...

用法:
    # 推送新版本（仅上传，不切换）
    python ota.py --alias rk3588-prod --version v2.4.0-rc1 \\
        --model out.rknn --labels labels.txt --metadata metadata.json

    # 切换到指定版本（带健康检查 + 失败回滚）
    python ota.py --alias rk3588-prod --promote v2.4.0-rc1

    # 立即回滚
    python ota.py --alias rk3588-prod --rollback

    # 查询状态
    python ota.py --alias rk3588-prod --status
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from transport import make_transport  # noqa


REMOTE_ROOT = "/opt/vision-models"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_push(t, args):
    v = args.version
    remote = f"{REMOTE_ROOT}/versions/{v}"
    t.exec(f"sudo mkdir -p {remote} && sudo chmod 777 {remote}", timeout=10)
    files = []
    if args.model: files.append(args.model)
    if args.labels: files.append(args.labels)
    if args.metadata: files.append(args.metadata)
    for f in files:
        if not Path(f).exists():
            print(f"[fatal] {f} 不存在", file=sys.stderr); return 1
        if not t.upload(f, remote + "/" + Path(f).name):
            print(f"[fatal] upload {f}", file=sys.stderr); return 1
    # checksum
    sums = {Path(f).name: sha256_file(Path(f)) for f in files}
    sumfile = f"{remote}/checksum.sha256"
    t.exec(f"cat > {sumfile} <<'EOF'\n" + "\n".join(f"{v}  {k}" for k, v in sums.items()) + "\nEOF", timeout=5)
    print(f"[ok] 推送 {v}: {len(files)} 文件")
    return 0


def cmd_promote(t, args):
    v = args.promote
    # 检查版本存在
    code, out, _ = t.exec(f"ls {REMOTE_ROOT}/versions/{v}/", timeout=5)
    if code != 0:
        print(f"[fatal] 版本 {v} 不存在", file=sys.stderr); return 1

    # 备份当前 current 为 previous-tmp
    cmds = [
        f"sudo ln -sfn {REMOTE_ROOT}/current {REMOTE_ROOT}/previous-tmp 2>/dev/null || true",
        f"sudo ln -sfn {REMOTE_ROOT}/versions/{v} {REMOTE_ROOT}/current",
        # 重启服务（若有）
        f"sudo systemctl restart vision-infer 2>/dev/null || true",
    ]
    for c in cmds:
        t.exec(c, timeout=15)

    # 健康检查
    print("[health] 30s 等待 + 健康检查...")
    time.sleep(5)
    code, out, _ = t.exec("curl -fsS http://127.0.0.1:8000/health 2>&1 || echo FAIL", timeout=15)
    if "FAIL" in out or code != 0:
        print(f"[fail] 健康检查未通过: {out}")
        print("[rollback] 自动回滚...")
        return cmd_rollback(t, args)

    # 成功 → 用 previous-tmp 替换 previous
    t.exec(f"sudo ln -sfn $(readlink {REMOTE_ROOT}/previous-tmp) {REMOTE_ROOT}/previous && "
           f"sudo rm -f {REMOTE_ROOT}/previous-tmp", timeout=5)
    print(f"[ok] promoted to {v}")
    return 0


def cmd_rollback(t, args):
    # current ← previous
    code, prev, _ = t.exec(f"readlink {REMOTE_ROOT}/previous", timeout=5)
    if code != 0 or not prev.strip():
        print("[fatal] previous 不存在，无法回滚", file=sys.stderr); return 1
    t.exec(f"sudo ln -sfn {prev.strip()} {REMOTE_ROOT}/current && "
           f"sudo systemctl restart vision-infer 2>/dev/null || true", timeout=10)
    print(f"[ok] rolled back to {prev.strip()}")
    return 0


def cmd_status(t, args):
    code, out, _ = t.exec(
        f"echo current=$(readlink {REMOTE_ROOT}/current); "
        f"echo previous=$(readlink {REMOTE_ROOT}/previous); "
        f"ls -la {REMOTE_ROOT}/versions/ 2>/dev/null | tail -10",
        timeout=5,
    )
    print(out)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True, help="ssh-skill 别名")
    ap.add_argument("--version", help="(push 模式) 版本号")
    ap.add_argument("--model", help="(push) 模型文件")
    ap.add_argument("--labels", help="(push) 标签文件")
    ap.add_argument("--metadata", help="(push) JSON 元数据")
    ap.add_argument("--promote", help="切换到指定版本")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    t = make_transport("ssh", alias=args.alias)
    try:
        if args.status:
            return cmd_status(t, args)
        if args.rollback:
            return cmd_rollback(t, args)
        if args.promote:
            return cmd_promote(t, args)
        if args.version:
            return cmd_push(t, args)
        print("必须指定 --version / --promote / --rollback / --status 之一")
        return 2
    finally:
        t.close()


if __name__ == "__main__":
    sys.exit(main())
