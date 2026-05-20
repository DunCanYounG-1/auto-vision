# MaixCAM 系列开发指南（Pro / MaixCAM2）

> 覆盖：**MaixCAM** / **MaixCAM-Pro** / **MaixCAM2**
> 注意：本 skill 默认你用**新版**（Pro 或 2），如果是老 MaixCAM（SG2002 早期版），方法相同但性能受限。

---

## 1. 硬件速览

| 设备 | SoC | NPU | 内存 | 屏幕 | 价格 |
|---|---|---|---|---|---|
| MaixCAM | SG2002 / K230 | 1 TOPS | 256MB | 2.3" 552×368 | ¥299 |
| **MaixCAM-Pro** | K230 | 1 TOPS @ INT8 | 512MB / 1GB | 2.3" 552×368 | ¥399 |
| **MaixCAM2** | AX620E | 18 TOPS @ INT8 | 512MB / 1GB | 2.3" 552×368 | ¥499 |

**重大差异**：MaixCAM-Pro 与 MaixCAM2 用**完全不同的工具链**！

| 设备 | 模型格式 | 转换工具链 | 后端 |
|---|---|---|---|
| MaixCAM / MaixCAM-Pro | `.cvimodel` + `.mud` | **tpu-mlir** (Sophgo) | Cvitek/算丰 NPU |
| MaixCAM2 | `.axmodel` + `.mud` | **pulsar2** (爱芯) | AX620E NPU |

---

## 2. MUD 文件（统一 API 的关键）

MUD = **M**odel **U**niversal **D**escription，是 Sipeed 的元数据格式（INI），把模型本体与平台细节解耦：

```ini
[basic]
type = cvimodel                      ; 或 axmodel
model = yolo11n_320x224.cvimodel     ; MaixCAM
; 或 (MaixCAM2)
model_npu = yolo11n_640x480_npu.axmodel
model_vnpu = yolo11n_640x480_vnpu.axmodel

[extra]
model_type = yolo11
input_type = rgb
mean = 0, 0, 0
scale = 0.00392156862, 0.00392156862, 0.00392156862
labels = labels.txt

[postprocess]
type = yolo11
anchors = ...
```

**好处**：MaixPy 代码完全一样，换设备只换 MUD 包。

---

## 3. 工作流：自训 YOLO11 → MaixCAM-Pro

### 3.1 训练 + 导出 ONNX（PC）
```bash
yolo train data=mydata.yaml model=yolo11n.pt imgsz=320 epochs=200
yolo export model=best.pt format=onnx opset=12 simplify=True imgsz=320
```

### 3.2 ONNX → cvimodel（Docker）
```bash
# 1. 拉 tpu-mlir 镜像
docker pull sophgo/tpuc_dev:v3.2

# 2. 启动容器
docker run -it --rm -v $PWD:/workspace sophgo/tpuc_dev:v3.2

# 3. 容器内
model_transform \
  --model_name yolo11n \
  --model_def best.onnx \
  --input_shapes [[1,3,320,320]] \
  --mean 0.0,0.0,0.0 \
  --scale 0.0039216,0.0039216,0.0039216 \
  --pixel_format rgb \
  --output_names "/model.23/Concat_3_output_0" \
  --test_input data\calib\test.jpg \
  --test_result yolo11n_outputs.npz \
  --mlir yolo11n.mlir

# 4. 生成 cali table
run_calibration yolo11n.mlir --dataset data\calib\ --input_num 100 -o yolo11n.cali_table

# 5. 部署 INT8
model_deploy \
  --mlir yolo11n.mlir \
  --quantize INT8 \
  --calibration_table yolo11n.cali_table \
  --chip cv181x \
  --model yolo11n_320x224.cvimodel
```

或用本 skill 的统一脚本：
```bash
python scripts\convert.py --target maixcam --onnx best.onnx --calib data\calib\ --imgsz 320
```

### 3.3 打包 MUD
```bash
# 把 cvimodel + labels.txt + yolo11n.mud 一起复制到板端
# 模板见 templates\maixpy_yolo\model\
```

### 3.4 上板 + 运行
```bash
# 板端 SSH 默认账号：root / root（IP 看 MaixVision 界面）
python scripts\deploy.py --target maixcam --host 192.168.1.20 --user root --pass root \
  --model yolo11n_320x224.cvimodel --remote /root/models/

# 在板端 MaixPy 中运行 templates\maixpy_yolo\main.py
```

---

## 4. 工作流：MaixCAM2（用 pulsar2）

### 4.1 安装 pulsar2
```bash
docker pull pulsar2:3.0  # 爱芯官方镜像
# 或参考 https://pulsar2-docs.readthedocs.io/zh/latest/user_guides_quick/quick_start.html
```

### 4.2 转换
```bash
docker run -it --rm -v $PWD:/data pulsar2:3.0 bash
# 容器内
pulsar2 build --input model.onnx --output_dir output --config config.json --target AX620E
```

详细配置 JSON 模板：本 skill `templates\maixpy_yolo\pulsar2_config_yolo11.json`。

或 Web UI 一键转换：
- **MaixHub 在线转换**：https://maixhub.com/model/convert
  - 上传 ONNX，选择 MaixCAM2，等几分钟下载 MUD 包，**最省事**

---

## 5. 板端 MaixPy 推理代码

`templates\maixpy_yolo\main.py` 最小示例：

```python
from maix import nn, camera, display, image

# 一行加载（自动从 MUD 解析）
detector = nn.YOLO11(model="/root/models/yolo11n.mud")

cam = camera.Camera(detector.input_width(), detector.input_height(), detector.input_format())
disp = display.Display()

while True:
    img = cam.read()
    objs = detector.detect(img, conf_th=0.5, iou_th=0.45)
    for o in objs:
        img.draw_rect(o.x, o.y, o.w, o.h, color=image.COLOR_RED)
        img.draw_string(o.x, o.y, f"{detector.labels[o.class_id]}:{o.score:.2f}",
                        color=image.COLOR_RED)
    disp.show(img)
```

---

## 6. MaixHub 在线方案（最省事路线）

如果只想做"换数据集 → 部署"，强烈推荐：

1. 上 https://maixhub.com/train 创建项目
2. 上传 YOLO 格式数据集，选目标设备（MaixCAM / Pro / 2）
3. 一键训练（云端 GPU）
4. 下载 `xxx.mud` + 模型文件
5. 复制到板端 `/root/models/`，跑 `nn.YOLO11(model="xxx.mud")`

**适用**：检测、分类、关键点、分割
**收费**：训练免费（带广告），上传你的模型还能拿 ¥30-¥2000 奖励

---

## 7. 关键工具链 / 文档

| 资源 | URL |
|---|---|
| MaixPy 主仓 | https://github.com/sipeed/MaixPy |
| MaixCDK (C++) | https://github.com/sipeed/MaixCDK |
| MaixPy Wiki | https://wiki.sipeed.com/maixpy/ |
| MaixCAM 转换文档 | https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam.html |
| MaixCAM2 转换文档 | https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam2.html |
| 自定义 YOLO | https://wiki.sipeed.com/maixpy/doc/zh/vision/customize_model_yolov8.html |
| MaixHub 模型库 | https://maixhub.com/model/zoo |
| tpu-mlir | https://github.com/sophgo/tpu-mlir |
| pulsar2 docs | https://pulsar2-docs.readthedocs.io/ |

---

## 8. 性能基线

| 设备 | 模型 | imgsz | FPS |
|---|---|---|---|
| MaixCAM | YOLO11n | 320×224 | 35 |
| MaixCAM-Pro | YOLO11n | 320×224 | 40 |
| **MaixCAM2** | YOLO11n | 640×480 | **90+** |
| MaixCAM2 | YOLO11s | 640×480 | 50 |

数据来源：Sipeed Wiki + 实测

---

## 9. 板端常用命令

```bash
# SSH 进板
ssh root@192.168.1.20      # 密码 root

# 查 MaixPy 版本
maixpy --version
cat /etc/maix_version

# 查模型加载情况
ls /root/models/

# 运行脚本（不通过 MaixVision）
python /root/main.py
```

板端 IDE：MaixVision https://wiki.sipeed.com/maixvision

---

## 10. 高频踩坑（详见 `knowledge\errors.md`）

1. **MaixCAM 与 MaixCAM2 模型不通用**：`.cvimodel` 不能跑在 MaixCAM2，反之亦然
2. **MUD 文件 `model_type` 写错**：`yolov8` vs `yolo11` 区别要分清
3. **MaixPy 老固件不识别 nn.YOLO11**：升级到 ≥ 4.7.0
4. **tpu-mlir Docker 体积大（10GB+）**：第一次拉镜像耐心等
5. **PyTorch ONNX 输出节点名变了**：导致 `model_transform` 找不到输出。**解决**：用 Netron 看实际输出名后传给 `--output_names`

---

## 11. 非 YOLO 任务

| 任务 | API |
|---|---|
| 分类 | `nn.Classifier(model="*.mud")` |
| 检测 | `nn.YOLO11/YOLOv8/YOLOv5(model="*.mud")` |
| 关键点 | `nn.YOLO11Pose(model="*.mud")` |
| 分割 | `nn.YOLO11Seg(model="*.mud")` |
| 人脸 | `nn.FaceDetector(...)` + `nn.FaceRecognizer(...)` |
| OCR | `nn.OCR(...)` |
| 自定义 | `nn.NN(model="*.mud")` + 自己写后处理 |

完整 API 见 https://wiki.sipeed.com/maixpy/api/maix/nn.html
