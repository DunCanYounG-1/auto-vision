# 运维闭环：OTA / 日志 / 看门狗 / 版本回滚 / Model Registry

> 把 AI 视觉 demo 推到"长跑生产"必须解决的运维问题。
> 适用：RK3588 / Jetson 量产场景；K230 / MaixCAM 部分支持。

---

## 1. 模型版本管理（Model Registry）

### 1.1 推荐目录结构
```
板端 /opt/vision-models/
├── current/         → symlink → versions/v2.3.1/
├── candidate/       → symlink → versions/v2.4.0-rc1/   (灰度中)
├── previous/        → symlink → versions/v2.3.0/       (回滚备份)
└── versions/
    ├── v2.3.0/
    │   ├── yolo11n.rknn
    │   ├── labels.txt
    │   ├── metadata.json   # 训练 commit、mAP、量化方式
    │   └── checksum.sha256
    ├── v2.3.1/
    └── v2.4.0-rc1/
```

### 1.2 metadata.json 标准字段
```json
{
  "model_name": "yolo11n",
  "version": "v2.3.1",
  "trained_at": "2026-05-15T10:23:00Z",
  "trained_commit": "abc123def",
  "dataset_version": "ds-2026-q2",
  "platform": "rk3588",
  "imgsz": 640,
  "quantization": "INT8",
  "calibration_size": 500,
  "metrics": {
    "mAP50-95": 0.612,
    "fps_640_3core": 95,
    "size_bytes": 6234890
  },
  "sha256": "abc..."
}
```

### 1.3 部署脚本（板端 sh，原子切换）
```bash
#!/bin/bash
# /opt/vision-models/promote.sh <version>
set -e
V=$1
[ -d /opt/vision-models/versions/$V ] || { echo "version $V not found"; exit 1; }
ln -sfn /opt/vision-models/current /opt/vision-models/previous-tmp
ln -sfn /opt/vision-models/versions/$V /opt/vision-models/current
# 重启推理服务
sudo systemctl restart vision-infer.service
sleep 5
# 健康检查
curl -fsS http://127.0.0.1:8000/health || { echo "health fail, rolling back"; /opt/vision-models/rollback.sh; exit 1; }
mv /opt/vision-models/previous-tmp /opt/vision-models/previous
echo "promoted $V"
```

---

## 2. OTA 升级

### 2.1 推荐架构：增量推送 + 健康检查 + 自动回滚

```
PC (本 skill)                板端 (vision-infer.service)
   │                              │
   ├──[1. SSH put 新版本]───────►│  /opt/vision-models/versions/v2.4.0-rc1/
   ├──[2. checksum 校验]─────────►│
   ├──[3. promote.sh v2.4.0]────►│  symlink 切换 + 服务 restart
   │                              │   ↓
   ├──[4. 等 30s 健康检查]──────►│  /health 端点
   │                              │
   └──[5. 失败 → rollback.sh]───►│  symlink 切回 previous
```

### 2.2 本 skill OTA 命令（已封装）
```bash
# 推送新模型 + 灰度
python scripts\ota.py --alias rk3588-prod --version v2.4.0-rc1 \
    --model out_rk3588.rknn --labels labels.txt --metadata metadata.json

# 切到 production
python scripts\ota.py --alias rk3588-prod --promote v2.4.0-rc1

# 回滚
python scripts\ota.py --alias rk3588-prod --rollback

# 查询当前/上一版
python scripts\ota.py --alias rk3588-prod --status
```

详见 `scripts\ota.py`。

---

## 3. 远程日志 / 远程崩溃诊断

### 3.1 标准做法：systemd + journald
板端 `/etc/systemd/system/vision-infer.service`：
```ini
[Unit]
Description=AI Vision Inference
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/vision-app
ExecStart=/opt/vision-app/main.py
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal
SyslogIdentifier=vision-infer

[Install]
WantedBy=multi-user.target
```

### 3.2 远程拉日志
```bash
# 最近 100 行
python ~\.claude\skills\ssh-skill\scripts\ssh_execute.py rk3588-prod \
    "journalctl -u vision-infer -n 100 --no-pager"

# 持续滚动（用 ssh-skill tunnel + 本地 tail）
python ~\.claude\skills\ssh-skill\scripts\ssh_execute.py rk3588-prod \
    "journalctl -u vision-infer -f"
```

### 3.3 崩溃自动 dump
板端 `/etc/sysctl.d/50-coredump.conf`：
```
kernel.core_pattern = /var/crash/core-%e-%p-%t
fs.suid_dumpable = 2
```
ulimit:
```bash
echo "* soft core unlimited" | sudo tee -a /etc/security/limits.conf
```

崩溃后远程拉 dump 用 `gdb python3 /var/crash/core-...` 分析。

### 3.4 K230 / MaixCAM 简化版
没有 systemd 时：
- K230: 在 CanMV `main.py` 包 `try/except`，崩溃写 `/sdcard/crash.log`
- MaixCAM: MaixPy 同上，或写 `/root/crash.log`，下次 SSH 读

---

## 4. 看门狗 / 健康检查

### 4.1 应用层看门狗
推理脚本内置 HTTP `/health` 端点：
```python
# vision-infer 内
from threading import Thread
from http.server import HTTPServer, BaseHTTPRequestHandler
import time

last_inference_at = time.time()

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            if time.time() - last_inference_at < 30:
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
            else:
                self.send_response(503); self.end_headers()
        # /metrics 端点导出 prometheus 格式

Thread(target=lambda: HTTPServer(("0.0.0.0", 8000), H).serve_forever(), daemon=True).start()
```

### 4.2 系统层 systemd 看门狗
```ini
[Service]
Type=notify
WatchdogSec=60
NotifyAccess=main
```
推理 loop 内每帧调 `sd_notify("WATCHDOG=1")`。

### 4.3 硬件看门狗（嵌入式必备）
- Jetson：CBoot 的 `nv_recovery` 已内置
- RK3588：`/dev/watchdog`，标准 ioctl
- K230：芯片自带 WDT，CanMV 暂未暴露 API → 用 RT-Smart 实现
- MaixCAM：MaixPy `from maix import watchdog`

---

## 5. Prometheus / 可观测性

```python
# 板端推理 loop 内
from prometheus_client import Counter, Histogram, start_http_server

infer_count = Counter("vision_infer_total", "总推理次数")
infer_latency = Histogram("vision_infer_latency_ms", "推理延迟 (ms)")

start_http_server(9100)  # /metrics 端点

while True:
    with infer_latency.time():
        out = model.run(frame)
    infer_count.inc()
```

PC 侧用 `prometheus + grafana` 拉所有板子的 metrics。
ssh-skill 隧道访问：`ssh_tunnel.py start rk3588-prod --remote-port 9100`.

---

## 6. 版本回滚演练

每次 OTA 上线**必须先演练回滚**：

```bash
# 1. 当前 v2.3.1
python scripts\ota.py --alias rk3588-prod --status
# {"current": "v2.3.1", "previous": "v2.3.0"}

# 2. 升级到 rc
python scripts\ota.py --alias rk3588-prod --version v2.4.0-rc1 ...
python scripts\ota.py --alias rk3588-prod --promote v2.4.0-rc1

# 3. 假装出问题，立即回滚
python scripts\ota.py --alias rk3588-prod --rollback

# 4. 验证回到 v2.3.1
python scripts\ota.py --alias rk3588-prod --status
```

---

## 7. 平台支持矩阵

| 运维能力 | K230 | MaixCAM | MaixCAM2 | RK3588 | Jetson |
|---|---|---|---|---|---|
| systemd 服务 | ❌ (无 Linux) | 🟡 (轻量 Linux) | 🟡 | 🟢 | 🟢 |
| journalctl 日志 | ❌ | 🟡 | 🟡 | 🟢 | 🟢 |
| HTTP /health | 🟡 (CanMV uasyncio) | 🟢 | 🟢 | 🟢 | 🟢 |
| 硬件 watchdog | 🟡 (RT-Smart) | 🟢 | 🟢 | 🟢 | 🟢 |
| OTA + symlink 版本切换 | 🟡 (SD 卡) | 🟢 | 🟢 | 🟢 | 🟢 |
| Prometheus metrics | ❌ | 🟡 | 🟡 | 🟢 | 🟢 |
| 远程 core dump | ❌ | 🟡 | 🟡 | 🟢 | 🟢 |

> K230 / MaixCAM 在轻量运维场景下推荐"SD 卡分区双 boot + 串口日志"的简化方案。
