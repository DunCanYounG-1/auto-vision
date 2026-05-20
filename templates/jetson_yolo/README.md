# Jetson Orin Nano Super YOLO 脚手架

> Orin Nano Super 8GB / JetPack 6.x / TensorRT 10 上跑 YOLO11.

---

## 文件清单

```
jetson_yolo\
├── README.md
├── main.py             板端推理（用 Ultralytics 高层 API，最简单）
├── main_trt.py         板端推理（直接 TensorRT Python API，更细控）
├── coco_labels.txt
├── deepstream_config\  DeepStream pipeline 配置（多路 RTSP 用）
│   ├── config_infer_primary_yolo11.txt
│   └── deepstream_app_config.txt
└── train.md
```

---

## 步骤 1：板端环境

```bash
# 装 Ultralytics（用 NVIDIA 推荐方式）
# 参考 https://docs.ultralytics.com/guides/nvidia-jetson/
pip install ultralytics
pip install -U jetson-stats        # jtop 性能监控

# 或用 jetson-containers（推荐生产）
git clone https://github.com/dusty-nv/jetson-containers
cd jetson-containers && bash install.sh
jetson-containers run $(autotag ultralytics)
```

---

## 步骤 2：生成 TRT engine

**TRT engine 必须在板上生成**（绑定 GPU 架构 + TRT 版本）。

```bash
# 板上跑
yolo export model=yolo11n.pt format=engine half=True imgsz=640 device=0
# 输出 yolo11n.engine（FP16）

# 或精细控制
trtexec --onnx=yolo11n.onnx --saveEngine=yolo11n.engine --fp16 --memPoolSize=workspace:1024
```

---

## 步骤 3：部署 + 运行

```bash
# 注册
python ..\..\scripts\detect.py --host 192.168.1.40 --user jetson --password jetson \
    --register-as jetson-dev

# 部署
python ..\..\scripts\deploy.py --alias jetson-dev \
    --src .\ --remote /home/jetson/yolo\
```

板上运行：
```bash
# Ultralytics 高层（最简单）
yolo predict model=yolo11n.engine source=0 show=True

# 或自己的 main.py
python3 main.py --engine yolo11n.engine --source 0

# MIPI-CSI 摄像头（Pi Camera v2 IMX219）
python3 main.py --engine yolo11n.engine --source csi
```

---

## 性能（Orin Nano Super 25W）

| 模型 | 精度 | imgsz | FPS |
|---|---|---|---|
| yolo11n | FP16 | 640 | 190 |
| yolo11s | FP16 | 640 | 125 |
| yolo11m | FP16 | 640 | 65 |

**INT8 慎用**：TRT 10.x INT8 对 YOLO 有兼容问题，建议 FP16。

---

## 性能调优

```bash
# 1. 锁最高频
sudo nvpmodel -m 2          # 25W MAXN_SUPER
sudo jetson_clocks

# 2. 关桌面省内存
sudo systemctl set-default multi-user.target
sudo reboot

# 3. 监控
jtop                        # 实时看 GPU/CPU/温度
```

多路视频流见 `deepstream_config\`，DeepStream 7.1 支持 8 路 1080p YOLO11n。

---

## 参考

- Ultralytics Jetson：https://docs.ultralytics.com/guides/nvidia-jetson/
- jetson-containers：https://github.com/dusty-nv/jetson-containers
- Jetson AI Lab：https://www.jetson-ai-lab.com/
- DeepStream-Yolo：https://github.com/marcoslucianops/DeepStream-Yolo

---

## 常见问题
参见 `..\..\knowledge\errors.md` 的 Jetson 章节。
