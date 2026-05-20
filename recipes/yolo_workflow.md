# YOLO 端到端工作流（4 平台通用）

> 这是**最常见**的视觉任务路径。从训练到上板的标准化流程。
> 适用：YOLOv5 / YOLOv8 / YOLO11（检测 / 姿态 / 分割）

---

## 阶段 0：路径分流

| 你的情况 | 推荐路径 |
|---|---|
| 用 COCO 80 类预训练，**不需要自定义类别** | 直接跳到"阶段 3：转换 + 部署"，用上游 model zoo 的预训练 |
| 有少量数据（< 1000 张），新手 | 上 **MaixHub / Roboflow** 在线训练，跳过本地训练 |
| 有自己的数据集，需要长期迭代 | 完整走"阶段 1-5" |

---

## 阶段 1：准备数据集

### 1.1 数据格式（YOLO 标准）
```
mydata\
├── images\
│   ├── train\
│   │   ├── 001.jpg
│   │   └── ...
│   └── val\
├── labels\
│   ├── train\
│   │   ├── 001.txt    # class cx cy w h（归一化 0-1）
│   │   └── ...
│   └── val\
└── data.yaml          # path / train / val / nc / names
```

### 1.2 标注工具
- **本地**：LabelImg（https://github.com/HumanSignal/labelImg）
- **在线协作**：Roboflow（https://roboflow.com/）、CVAT（https://github.com/cvat-ai/cvat）

### 1.3 校准集（关键！量化用）
- 不需要标注，但要覆盖**真实部署场景**
- 数量：**≥ 200 张**（最低 50，越多越稳）
- 准备方法：从训练集随机抽 + 实际场景拍摄
- 放在独立目录：`data\calib\*.jpg`

---

## 阶段 2：训练（Ultralytics 统一）

```bash
pip install ultralytics

# 命令行训练
yolo train data=mydata\data.yaml model=yolo11n.pt imgsz=640 epochs=100 batch=16 device=0

# 或用 Python API（更灵活）
python -c "
from ultralytics import YOLO
model = YOLO('yolo11n.pt')   # n/s/m/l/x 任选
model.train(data='mydata/data.yaml', imgsz=640, epochs=100, batch=16, device=0)
"
```

### imgsz 选择建议（决定后续平台性能）

| 平台 | 推荐 imgsz | 备注 |
|---|---|---|
| K230 / MaixCAM | **320** | 1 TOPS 算力够用，省内存 |
| MaixCAM2 | 640 | 18 TOPS 足以 |
| RK3588 | **640** | 6 TOPS NPU 标配 |
| Jetson Orin Nano Super | 640-1280 | 算力余量大 |

**imgsz 必须 32 的倍数**：320 / 416 / 512 / 640 / 768 / 1024

### 模型大小选择

| 模型 | 参数 | 适合算力 |
|---|---|---|
| yolo11n | 2.6M | K230 / MaixCAM / RK3568 |
| yolo11s | 9.4M | MaixCAM2 / RK3576 |
| yolo11m | 20.1M | RK3588 / Jetson Orin Nano Super |
| yolo11l | 25.3M | Jetson Orin NX / Thor |

---

## 阶段 3：导出 ONNX（4 平台共同入口）

```bash
# 标准命令（4 平台都用这条）
yolo export model=runs\detect\train\weights\best.pt format=onnx \
    opset=12 simplify=True imgsz=640 dynamic=False

# 输出 best.onnx
```

**强制要求**（违反则后续转换 90% 概率出错）：
- `opset=12`（nncase / tpu-mlir / pulsar2 都兼容）
- `simplify=True`（内部跑 onnxsim）
- `dynamic=False`（固定 shape）

### 3.1 ONNX 自检
```bash
python -c "
import onnx
m = onnx.load('best.onnx')
onnx.checker.check_model(m)
for i in m.graph.input:
    dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
    assert all(d > 0 for d in dims), f'输入 {i.name} 含动态轴 {dims}'
    print(i.name, dims)
print('OK')
"
```

### 3.2 RK3588 特殊：用 Rockchip 优化版 export
```python
# Ultralytics 在 RKNN 模式下会自动启用优化（拆 3 输出）
yolo export model=best.pt format=rknn name=rk3588 imgsz=640 int8=True data=mydata\data.yaml
```
详见 https://docs.ultralytics.com/integrations/rockchip-rknn/

---

## 阶段 4：转换为目标格式

按平台拆开（本 skill 提供统一前端：`scripts\convert.py`）：

### 4.1 K230 → kmodel
```bash
python scripts\convert.py --target k230 --onnx best.onnx --calib data\calib\ --imgsz 320
# 内部走 nncase Python API（也可参考官方 test_yolo11.zip）
```

### 4.2 MaixCAM → cvimodel（Docker）
```bash
python scripts\convert.py --target maixcam --onnx best.onnx --calib data\calib\ --imgsz 320
# 或上 https://maixhub.com/model/convert 一键
```

### 4.3 MaixCAM2 → axmodel（Docker）
```bash
python scripts\convert.py --target maixcam2 --onnx best.onnx --calib data\calib\ --imgsz 640
```

### 4.4 RK3588 → rknn
```bash
# 必须在 x86 Linux 上跑
python scripts\convert.py --target rk3588 --onnx best.onnx --calib data\calib\ --imgsz 640

# 或 Ultralytics 一键（更省事）
yolo export model=best.pt format=rknn name=rk3588 imgsz=640 int8=True data=mydata\data.yaml
```

### 4.5 Jetson Orin Nano Super → engine
```bash
# 在板上跑（engine 文件与 GPU 绑定）
yolo export model=best.pt format=engine half=True imgsz=640 device=0
```

### 4.6 精度对比（必做）

转换后必须验证精度：

```python
# PC 端跑 ONNX 基线
from ultralytics import YOLO
y_onnx = YOLO('best.onnx')
m_onnx = y_onnx.val(data='mydata/data.yaml')   # 拿到 mAP

# 板端跑量化后模型（用 templates\<target>_yolo\val.py）
# 对比 mAP，掉点 > 3% → 校准集需扩充或换 method
```

---

## 阶段 5：上板 + 跑通

### 5.1 注册板子到 ssh-skill（一次性）
```bash
python scripts\detect.py --host 192.168.1.30 --user rock --password rock \
    --register-as rk3588-lab
```

### 5.2 部署
```bash
# 部署模型 + 推理脚本一起上
python scripts\deploy.py --alias rk3588-lab \
    --src templates\rk3588_yolo\ \
    --remote /home/rock/yolo/ \
    --run "cd /home/rock/yolo && python3 main.py --model yolo11n.rknn"
```

### 5.3 摄像头自检
```bash
python scripts\camera_probe.py --alias rk3588-lab --target rk3588 --output frame.jpg
# 在本地打开 frame.jpg 确认画面正常
```

### 5.4 性能测试
```bash
python scripts\benchmark.py --alias rk3588-lab --target rk3588 \
    --model /home/rock/yolo/yolo11n.rknn --imgsz 640 --iters 200 \
    --output report.md
```

---

## 速查：4 平台一图流

```
                        训练 (PC)
                            │
                yolo train model=yolo11n.pt
                            │
                            ▼
                     best.pt
                            │
            yolo export format=onnx opset=12
                            │
                            ▼
                      best.onnx ───────────┐
              ┌────────────┼────────────┐  │
              ▼            ▼            ▼  ▼
          nncase      tpu-mlir     pulsar2  rknn  trtexec
          (K230)      (MaixCAM)    (CAM2)   (RK)   (Jetson)
              │           │           │      │       │
              ▼           ▼           ▼      ▼       ▼
          .kmodel     .cvimodel    .axmodel .rknn .engine
              │           │           │      │       │
              └───────────┴─── SSH ───┴──────┴───────┘
                            │
                  scripts\deploy.py
                            │
                            ▼
                      板端推理 + 摄像头
```

---

## 非 YOLO 任务索引

如果不是 YOLO 检测，按下表分流：

| 任务 | 推荐模型 | 4 平台都能跑 |
|---|---|---|
| 分类 | MobileNetV3 / ResNet18 | ✅ |
| 分割 | YOLO11-seg / DeepLabV3 | ✅ |
| 姿态 | YOLO11-pose / HRNet | ✅ |
| 人脸检测 | RetinaFace / YuNet | ✅ |
| 人脸识别 | ArcFace / FaceNet | ✅ |
| OCR 检测 | PP-OCRv4 det | ✅ |
| OCR 识别 | PP-OCRv4 rec / CRNN | ✅ |
| 车牌 | LPRNet | ✅（RK3588 / MaixCAM2 性能更好） |
| ByteTrack 跟踪 | + 任意检测器 | ✅ |
| **VLM / 多模态** | NanoLlm / VILA / NanoOWL | ❌ 仅 Jetson Orin Nano Super |

每个平台都有现成 example：
- K230 → `kendryte\K230_training_scripts`
- MaixCAM → MaixHub Model Zoo
- RK3588 → `airockchip\rknn_model_zoo`
- Jetson → `dusty-nv\jetson-inference` + Jetson AI Lab

---

## 决策树：我应该用哪个平台？

```
预算 ≤ ¥500，原型/教学 ──→ K230 / CanMV-K230
预算 ≤ ¥500，带屏幕     ──→ MaixCAM / MaixCAM-Pro
预算 ¥500-¥1000，要 NPU 强 ──→ MaixCAM2（18 TOPS） / RK3588
预算 > ¥1500，要 GPU 通用算力 ──→ Jetson Orin Nano Super
要跑 LLM / VLM       ──→ Jetson Orin Nano Super
要多路视频（4+ 1080p）──→ Jetson Orin Nano Super + DeepStream
要做工业批量产品     ──→ RK3588（生态成熟，成本低）
```
