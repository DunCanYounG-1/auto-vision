# RK3588 RKNN YOLO 脚手架

> Radxa Rock 5B / Orange Pi 5 / ArmSoM 等 RK3588 板上跑 YOLO11n。

---

## 文件清单

```
rk3588_yolo\
├── README.md
├── main.py             板端推理主程序
├── postprocess.py      YOLO11 后处理（CPU，对应 rknn_model_zoo 优化输出）
├── coco_labels.txt
├── model\              放 .rknn 文件
│   └── (yolo11n.rknn)  自己转换得到
└── train.md            训练 + 转换索引
```

---

## 步骤 1：获取 .rknn

```bash
# 方案 A：用 rknn_model_zoo 一键脚本（最快）
git clone https://github.com/airockchip/rknn_model_zoo
cd rknn_model_zoo/examples/yolo11/python
# 它自带 ONNX 和转换脚本
python convert.py ../model/yolo11n.onnx rk3588 i8 yolo11n.rknn

# 方案 B：本 skill 统一脚本
python ..\..\scripts\convert.py --target rk3588 --onnx best.onnx \
    --calib ..\..\data\calib\ --imgsz 640

# 方案 C：Ultralytics 一键
yolo export model=best.pt format=rknn name=rk3588 imgsz=640 int8=True data=mydata\data.yaml
```

把得到的 `yolo11n.rknn` 放到 `model\` 目录。

---

## 步骤 2：板端环境

```bash
# 板上一次性安装
sudo apt update && sudo apt install -y python3-rknnlite2 v4l-utils

# 升级 NPU runtime（如有需要）
sudo apt install --reinstall rknpu2-rk3588
```

---

## 步骤 3：部署 + 运行

```bash
# 注册
python ..\..\scripts\detect.py --host 192.168.1.30 --user rock --password rock \
    --register-as rk3588-lab

# 部署
python ..\..\scripts\deploy.py --alias rk3588-lab \
    --src .\ --remote /home/rock/yolo\ \
    --run "cd /home/rock/yolo && python3 main.py --model model/yolo11n.rknn --source 0"
```

---

## main.py 用法

```bash
# USB UVC 摄像头
python3 main.py --model model/yolo11n.rknn --source 0

# MIPI 摄像头（RK3588 常见 /dev/video11）
python3 main.py --model model/yolo11n.rknn --source 11

# 视频文件
python3 main.py --model model/yolo11n.rknn --source test.mp4

# 三核 NPU
python3 main.py --model model/yolo11n.rknn --source 0 --cores 0_1_2
```

---

## 性能（实测 RK3588）

| 配置 | FPS |
|---|---|
| yolo11n 640 INT8 单核 | 35 |
| yolo11n 640 INT8 **三核** | **95** |
| yolo11s 640 INT8 三核 | 60 |

---

## 参考

- rknn_model_zoo YOLO11：https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolo11
- Ultralytics RKNN：https://docs.ultralytics.com/integrations/rockchip-rknn/

---

## 常见问题
参见 `..\..\knowledge\errors.md` 的 RK3588 章节。
