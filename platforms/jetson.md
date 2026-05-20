# Jetson Orin Nano Super 8GB 开发指南

> 默认目标：**Jetson Orin Nano Super Developer Kit 8GB**（67 TOPS, JetPack 6.x, TensorRT 10）
> 也兼容：Orin Nano 普通版（8GB/4GB，可通过 JetPack 6.1+ 软件升级到 Super 模式）

---

## 1. 硬件速览

- SoC：Tegra Orin（6× Cortex-A78AE + Ampere GPU + 2× NVDLA）
- 算力：**67 TOPS（INT8 + Sparse）**，相比普通 Orin Nano 提升 1.7×
- 内存：8GB LPDDR5
- 接口：2× MIPI-CSI、GbE、4× USB3.2、PCIe x4、HDMI、40-pin GPIO
- 价格：$249（开发套件）
- 功耗：7W / 15W / 25W 三档

> **关键事实**：Orin Nano Super 与普通 Orin Nano **硬件完全一样**，差异在 JetPack ≥ 6.1 解锁了 Super 模式。已有 Orin Nano 用户**仅需软件升级**即可获得 67 TOPS。

---

## 2. 软件栈

```
┌──────────────────────────────────────┐
│ 你的代码（Python / C++）            │
├──────────────────────────────────────┤
│ Ultralytics / DeepStream / Triton    │  ← 应用框架
├──────────────────────────────────────┤
│ TensorRT 10 / cuDNN 9 / CUDA 12.6    │  ← 推理 runtime
├──────────────────────────────────────┤
│ Ubuntu 22.04 (L4T 36.4)              │  ← JetPack 6.2
└──────────────────────────────────────┘
```

---

## 3. 第一步：刷机（JetPack 6.2）

### 3.1 SD 卡刷写（最简单）
1. 下载镜像：https://developer.nvidia.com/embedded/jetpack-sdk-62
2. 用 BalenaEtcher 写入 64GB+ SD 卡（A2 卡更好）
3. 插入 Orin Nano，HDMI/USB 键鼠首次开机引导

### 3.2 NVMe 启动（推荐生产用）
1. 先用 SD 卡引导
2. `sudo apt install nvidia-l4t-tools`，然后用 SDK Manager 把系统刷到 NVMe SSD
3. 速度提升 5-10×

### 3.3 设置 Super 模式（25W）
```bash
sudo nvpmodel -m 2          # 25W MAXN_SUPER 模式
sudo jetson_clocks          # 锁最高频
nvpmodel -q                 # 查询当前模式
```

---

## 4. 端到端工作流（YOLO11）

### 4.1 装基础工具
```bash
# 装 jetson-stats（性能监控）
sudo pip3 install -U jetson-stats
jtop                                  # 实时查看 GPU/CPU/温度/功耗

# 装 PyTorch（NVIDIA 预编译版）
# 参考 https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/
# 或用 jetson-containers
```

### 4.2 推荐路径 A：Ultralytics 一键（最简单）
```bash
pip install ultralytics
yolo export model=yolo11n.pt format=engine half=True device=0 imgsz=640
# 生成 yolo11n.engine（TensorRT FP16）

# 推理验证
yolo predict model=yolo11n.engine source=test.jpg device=0
```

官方指南：https://docs.ultralytics.com/guides/nvidia-jetson/

### 4.3 推荐路径 B：trtexec（更细控制）
```bash
# Step 1：PT → ONNX
yolo export model=yolo11n.pt format=onnx opset=12 simplify=True imgsz=640

# Step 2：ONNX → TRT engine
/usr/src/tensorrt/bin/trtexec \
  --onnx=yolo11n.onnx \
  --saveEngine=yolo11n.engine \
  --fp16 \
  --memPoolSize=workspace:1024
```

### 4.4 推荐路径 C：DeepStream（生产多路）
适合：多路 RTSP 视频流分析、复杂业务 pipeline

```bash
# 装 DeepStream
sudo apt install deepstream-7.1

# 用 marcoslucianops/DeepStream-Yolo
git clone https://github.com/marcoslucianops/DeepStream-Yolo
cd DeepStream-Yolo
# 编译 nvdsinfer_yolo 插件，按 README 配置 yolo11n
```

详见 https://docs.ultralytics.com/guides/deepstream-nvidia-jetson/

### 4.5 推荐路径 D：jetson-containers（容器化最稳）
```bash
git clone https://github.com/dusty-nv/jetson-containers
cd jetson-containers
bash install.sh

# 跑 PyTorch 容器
jetson-containers run $(autotag l4t-pytorch)

# 跑 ultralytics 容器
jetson-containers run $(autotag ultralytics)
```
**优点**：所有依赖隔离，免去 `pip install` 地狱。

---

## 5. 性能基线（Orin Nano Super 25W，YOLO11 实测）

| 模型 | 精度 | imgsz | 延迟 (ms) | FPS |
|---|---|---|---|---|
| YOLO11n | FP16 | 640 | ~5.3 | 190 |
| YOLO11s | FP16 | 640 | ~7.9 | 125 |
| YOLO11m | FP16 | 640 | ~15.5 | 65 |
| YOLO11l | FP16 | 640 | ~19.9 | 50 |
| YOLO11n | FP32 | 640 | ~8.6 | 115 |

INT8 在 TRT 10.x 上**对 YOLO 有兼容问题**，默认走 FP16。

数据来源：Ultralytics 官方 benchmark（Orin NX 数据，Orin Nano Super 略低）

---

## 6. 关键工具链 / 文档

| 资源 | URL |
|---|---|
| JetPack 6.x 下载 | https://developer.nvidia.com/embedded/jetpack-sdk-62 |
| TensorRT 文档 | https://docs.nvidia.com/deeplearning/tensorrt/ |
| **Ultralytics Jetson 指南** | https://docs.ultralytics.com/guides/nvidia-jetson/ |
| Ultralytics TensorRT | https://docs.ultralytics.com/integrations/tensorrt/ |
| jetson-inference (Hello AI World) | https://github.com/dusty-nv/jetson-inference |
| **jetson-containers (★★★)** | https://github.com/dusty-nv/jetson-containers |
| **Jetson AI Lab** | https://www.jetson-ai-lab.com/ |
| DeepStream SDK | https://developer.nvidia.com/deepstream-sdk |
| DeepStream-Yolo | https://github.com/marcoslucianops/DeepStream-Yolo |
| NanoOWL (开放词检测) | https://github.com/NVIDIA-AI-IOT/nanoowl |
| jetson-stats | https://github.com/rbonghi/jetson_stats |
| 论坛 | https://forums.developer.nvidia.com/c/embedded/jetson-orin-nano |

---

## 7. 板端常用命令

```bash
# 系统/版本
sudo apt show nvidia-jetpack | grep Version
cat /etc/nv_tegra_release

# 功耗/温度/利用率
jtop                            # 全局监控
tegrastats                      # 命令行版

# CUDA
nvcc --version
python3 -c "import torch; print(torch.cuda.is_available())"

# TensorRT
python3 -c "import tensorrt; print(tensorrt.__version__)"
/usr/src/tensorrt/bin/trtexec --help | head -20

# 摄像头
v4l2-ctl --list-devices             # USB UVC
nvgstcapture-1.0                    # MIPI-CSI（IMX219 等）
gst-launch-1.0 nvarguscamerasrc ! 'video/x-raw(memory:NVMM)' ! nvvidconv ! autovideosink
```

---

## 8. 高频踩坑（详见 `knowledge\errors.md`）

1. **TRT 10 INT8 报错 / 精度爆掉**：YOLO 系列在 TRT 10 INT8 上不稳定。**解决**：用 FP16，性能损失可接受
2. **OOM**：8GB 内存有限，跑大模型时关掉桌面（`sudo systemctl stop gdm`）省 1GB
3. **trt engine 跨机不通用**：`.engine` 文件绑定 GPU 架构，必须在目标机生成
4. **pip 装 onnxruntime 装到 CPU 版**：要用 `onnxruntime-gpu` 或 NVIDIA NGC 容器
5. **torch.cuda.is_available()=False**：装错 PyTorch wheel（要 NVIDIA Jetson 专用版，不是 PyPI x86 版）。**解决**：用 jetson-containers
6. **`Could not load library libcudnn_cnn_infer.so.8`**：JetPack 6 是 cuDNN 9，老代码硬编码 8。**解决**：重装或建软链

---

## 9. 多路视频流（DeepStream pipeline）

典型 4 路 1080p YOLO 检测：

```
RTSP × 4 → nvurisrcbin → nvstreammux → nvinfer (YOLO) → nvtracker
        → nvstreamdemux → nvdsosd → nveglglessink (显示) / kafka (推送)
```

`templates\jetson_yolo\deepstream_app_config.txt` 内有完整配置示例。

参考：https://docs.ultralytics.com/guides/deepstream-nvidia-jetson/

---

## 10. 非 YOLO 任务（jetson-inference / Jetson AI Lab）

| 任务 | 资源 |
|---|---|
| 分类 | jetson-inference `imagenet.py` |
| 检测 | jetson-inference `detectnet.py` (SSD/YOLO) |
| 分割 | jetson-inference `segnet.py` |
| 姿态 | jetson-inference `posenet.py` |
| 人脸 / Re-ID | DeepStream + nvtracker |
| **VLM / 多模态** | Jetson AI Lab → Live Llava / VILA / NanoLlm |
| **Open-Vocab 检测** | https://github.com/NVIDIA-AI-IOT/nanoowl |

---

## 11. Orin Nano 8GB 内存优化技巧

8GB 共享 LPDDR5 是主要瓶颈，建议：

```bash
# 关掉桌面 GUI（省 ~1GB）
sudo systemctl set-default multi-user.target
sudo reboot

# 增加 swap（用 NVMe 加 8G）
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 关 ZRAM（如果用真 swap）
sudo systemctl disable nvzramconfig
```

跑大模型（如 7B LLM Q4）前必须做这几步。
