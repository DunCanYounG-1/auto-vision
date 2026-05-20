# 摄像头完整链路：接入 / 标定 / 畸变 / ISP / 多摄同步

> 不少"模型精度差"的问题根因在摄像头链路，而非模型本身。本文档覆盖关键环节。

---

## 1. 摄像头类型与接口

| 接口 | 典型摄像头 | 平台支持 | 备注 |
|---|---|---|---|
| **USB UVC** | 任何 USB 摄像头、网课摄像头 | 全平台 | 即插即用，最易上手 |
| **MIPI-CSI** | OV5640 / IMX219 / IMX477 / GC2093 / OV02K10 | K230 / MaixCAM / RK3588 / Jetson | 性能好，需 DTB 适配 |
| **IP / RTSP** | 海康 / 大华 / Onvif | RK3588 / Jetson | 多路视频流首选 |
| **GMSL** | 车载摄像头 | RK3588 (扩展板) / Jetson | 工业 / 车规 |

---

## 2. 自检 / 探测（先确认接通）

本 skill 已提供 `scripts\camera_probe.py`，自动回传一帧 JPEG：
```bash
# UVC
python scripts\camera_probe.py --alias rk3588-lab --target rk3588 --output probe.jpg

# Jetson MIPI-CSI (nvarguscamera)
python scripts\camera_probe.py --alias jetson-dev --target jetson --csi --output probe.jpg

# K230 / MaixCAM：MaixPy / CanMV 内置
```

如果黑屏 / 报错，先按这个顺序排查：
```bash
# Linux 板上
v4l2-ctl --list-devices             # 看 /dev/video* 节点
v4l2-ctl --list-formats-ext         # 看支持的格式 + 分辨率
dmesg | grep -i imx                 # 看 MIPI 驱动加载

# Jetson 特殊
nvgstcapture-1.0                     # MIPI 摄像头预览
gst-launch-1.0 nvarguscamerasrc ! 'video/x-raw(memory:NVMM),width=1280,height=720' ! nvvidconv ! autovideosink

# RK3588 特殊（MIPI 通常 /dev/video11）
gst-launch-1.0 v4l2src device=/dev/video11 ! videoconvert ! autovideosink
```

---

## 3. 标定（Calibration）

### 3.1 为什么要标定
- 模型在固定 imgsz（如 640×640）上训练，**镜头畸变会让物体形变**，影响精度
- 测距 / 测尺寸 / 工业检测必须先标定
- 多摄拼接 / 立体视觉强制要求

### 3.2 标定流程（OpenCV 标准）
```bash
# 1. 准备棋盘格（推荐 9×6 内角点，3cm 格）
#    打印或买现成的：https://markhedleyjones.com/projects/calibration-checkerboard-collection

# 2. PC 上拍 20-30 张不同角度的棋盘照片（板端摄像头拍，传回 PC）
python scripts\camera_probe.py --alias rk3588-lab --target rk3588 \
    --output calib_imgs\img_001.jpg
# 重复 20+ 次，调整角度

# 3. 跑 OpenCV 标定（PC 上）
python -m utils.calibrate --imgs calib_imgs\ --cbsize 9x6 --square 3.0 \
    --output camera_intrinsics.npz
# 输出 K（内参矩阵）、D（畸变系数）
```

参考实现：https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html

### 3.3 板端去畸变（推理前）
```python
import cv2, numpy as np
data = np.load("camera_intrinsics.npz")
K, D = data["K"], data["D"]
# 初始化 remap 表（只算一次）
h, w = 480, 640
newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)
map1, map2 = cv2.initUndistortRectifyMap(K, D, None, newK, (w, h), cv2.CV_16SC2)

# 每帧推理前
while True:
    frame = cap.read()
    undistorted = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
    detections = model.predict(undistorted)
```

> **rule of thumb**：广角 / 鱼眼 / 工业镜头必标定；普通 USB 摄像头窄角度可跳过。

---

## 4. ISP / 曝光 / 白平衡

### 4.1 v4l2-ctl 调参（Linux 通用）
```bash
# 列出所有可调参数
v4l2-ctl -d /dev/video0 --list-ctrls
# 示例输出：
#   brightness 0x00980900 (int)  : min=-64 max=64 step=1 default=0 value=0
#   exposure_auto 0x009a0901 (menu) : min=0 max=3 default=3 value=3
#   exposure_absolute 0x009a0902 (int) : min=1 max=5000 step=1 value=156

# 关自动曝光，手动设
v4l2-ctl -d /dev/video0 --set-ctrl=exposure_auto=1
v4l2-ctl -d /dev/video0 --set-ctrl=exposure_absolute=300

# 关自动白平衡
v4l2-ctl -d /dev/video0 --set-ctrl=white_balance_temperature_auto=0
v4l2-ctl -d /dev/video0 --set-ctrl=white_balance_temperature=4000
```

**为什么要手动**：自动曝光在快速变化场景（如行人穿过强光区）会导致检测框抖动。

### 4.2 Jetson Argus ISP
Jetson 的 nvargus 提供更强的 ISP，写 GStreamer 时控制：
```bash
gst-launch-1.0 nvarguscamerasrc \
    aelock=true \                # 锁曝光
    awblock=true \               # 锁白平衡
    gainrange='1 16' \           # gain 范围
    exposuretimerange='5000000 5000000' \    # 5ms 曝光
    ispdigitalgainrange='1 1' \
  ! 'video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1' \
  ! ...
```

### 4.3 K230 / MaixCAM
- K230 CanMV：`sensor.set_auto_exposure(False)` + `sensor.set_exposure(value)`
- MaixPy：`camera.exposure(us)`、`camera.gain(db)`、`camera.awb(False)`

---

## 5. 帧率 / 分辨率匹配

**陷阱**：摄像头能出 30 FPS @ 1080p，但模型只能 15 FPS @ 640×640。**多余的帧浪费 NPU**。

```python
# OpenCV
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))  # MJPG 比 YUYV 快
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
```

**多线程：取流 / 推理解耦**
```python
import queue, threading

q = queue.Queue(maxsize=2)
def grab():
    while True:
        ok, frame = cap.read()
        if not ok: break
        if q.full(): q.get_nowait()
        q.put(frame)
threading.Thread(target=grab, daemon=True).start()

while True:
    frame = q.get()
    # 推理（旧帧已被丢弃）
```

---

## 6. 多摄同步

### 6.1 软同步（最简单）
```python
caps = [cv2.VideoCapture(i) for i in [0, 1, 2, 3]]
while True:
    # 几乎同时读
    frames = [c.read()[1] for c in caps]
    # 处理...
```

误差通常 < 1 帧（30 FPS 下 < 33ms），多数检测场景够用。

### 6.2 硬同步（工业级）
- 主从模式：一个 sensor 出 trigger 信号，其他 sensor 接收
- Jetson 提供 `frame_id` 时间戳：`cap.get(cv2.CAP_PROP_POS_MSEC)`
- RK3588 + 多 MIPI 通道支持硬同步 trigger（需电路板设计）

### 6.3 立体视觉
若双目测深度：
```python
import cv2
left_K = ...; right_K = ...   # 左右内参
R, T = ...                    # 标定得到的旋转/平移
stereo = cv2.StereoBM_create(numDisparities=128, blockSize=15)
disp = stereo.compute(left_gray, right_gray)
depth = (left_K[0,0] * baseline) / disp
```

---

## 7. RTSP / IP 摄像头

```python
# OpenCV
cap = cv2.VideoCapture("rtsp://admin:pass@192.168.1.100:554/Streaming/Channels/101")

# GStreamer 拉流 + 硬解（Jetson / RK3588 推荐）
pipeline = "rtspsrc location=rtsp://... ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink"
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
```

延迟优化：`!latency=100 drop-on-latency=true`

---

## 8. 摄像头排障速查表

| 现象 | 可能原因 | 排查 |
|---|---|---|
| `/dev/video*` 不存在 | 驱动未加载 | `dmesg \| grep -i sensor` |
| 黑屏 / 全黑帧 | 曝光太低 / lens cap 没拆 / 信号线 | 用 `nvgstcapture` 或 `gst-launch` 验证 |
| 偏色 / 偏粉 | 白平衡错 | 锁白平衡 + 标定色卡 |
| 帧率不稳 | 自动曝光 + 暗光 | 锁曝光 |
| MIPI 摄像头不识别 | DTB 没配 | 查板厂手册改 dts，重编 |
| RTSP 卡顿 | 带宽 / 解码瓶颈 | 用硬解 (nvv4l2decoder) |
| 检测框抖动 | 自动曝光波动 | 锁曝光 + 调对比度 |

---

## 9. 平台特定示例

### K230 / CanMV
```python
from media.sensor import *
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(width=640, height=480)
sensor.set_auto_exposure(False)
sensor.set_exposure(2000)         # us
sensor.run()
img = sensor.snapshot()
```

### MaixCAM / MaixPy
```python
from maix import camera
cam = camera.Camera(640, 480)
cam.exposure(2000)                # us
cam.gain(2.0)                     # dB
cam.awb(False)
img = cam.read()
```

### RK3588（OpenCV）
```python
cap = cv2.VideoCapture(11)        # MIPI 常见 /dev/video11
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
```

### Jetson Orin Nano Super
见 `templates\jetson_yolo\main.py` 的 `CSI_PIPELINE`。
