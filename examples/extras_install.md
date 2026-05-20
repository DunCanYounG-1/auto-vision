# 可选依赖（extras）安装指南

> codex R3 收尾建议项 #4：减少用户踩坑

auto-vision 核心 = `ultralytics + onnx + onnxsim + paramiko`（必装）
其他都是 **optional extras**，按需安装。

---

## 核心依赖（必装）

```bash
pip install ultralytics onnx onnxsim onnxruntime paramiko pyyaml opencv-python
```

## extras: 按任务安装

### Detection + Tracking 完整
```bash
pip install supervision     # sv.Detections 统一接口 + LineZone + Annotators
pip install boxmot          # ByteTrack / BoT-SORT / OC-SORT / StrongSORT
```

### OCR
```bash
pip install paddleocr       # PP-OCR det+rec
# 国内镜像加速:
pip install paddleocr -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### MOT 评测
```bash
pip install motmetrics      # MOTA / IDF1 / id_switches
```

### Image Quality (image_quality/lowlight 的 model 模式)
```bash
# Zero-DCE-lite 需要额外下载模型
# 仅 RK3588 / MaixCAM2 / Jetson 启用
```

### 平台特定

#### RK3588 转换（x86 Linux 限定）
```bash
git clone https://github.com/airockchip/rknn-toolkit2
cd rknn-toolkit2/rknn-toolkit2/packages
pip install rknn_toolkit2-2.3.0-cp310-cp310-linux_x86_64.whl
```

#### K230 nncase
```bash
sudo apt install -y dotnet-sdk-7.0
pip install nncase==2.10.0
wget https://github.com/kendryte/nncase/releases/download/v2.10.0/nncase_kpu-2.10.0-py2.py3-none-manylinux_2_24_x86_64.whl
pip install nncase_kpu-*.whl
```

#### Jetson Savant pipeline
```bash
# 不需要 pip，走 Docker
docker pull ghcr.io/insight-platform/savant-deepstream:latest
```

#### MaixCAM 转换
```bash
# 不需要 pip，走 Docker
docker pull sophgo/tpuc_dev:v3.2          # MaixCAM/Pro
docker pull pulsar2:3.0                    # MaixCAM2
```

---

## 一键全装（开发环境推荐）

```bash
conda activate yolo_env

pip install ultralytics onnx onnxsim onnxruntime paramiko pyyaml opencv-python \
            supervision boxmot paddleocr motmetrics
```

预计 ~3 GB 磁盘，~5 分钟下载。

---

## 验证

```bash
python scripts\env_check.py --target all
# → 列出所有依赖状态，缺哪个装哪个
```

---

## 缺依赖时的行为（codex 红线 #4）

- 缺 `motmetrics` → `eval_mot.py` 返回 `{status: "missing_dependency"}`，不崩
- 缺 `paddleocr` → `OCRPipeline.predict()` 返回空 Detections + warning
- 缺 `supervision` → 自动 fallback 到 `DetectionsCompat`，接口兼容
- 缺 `boxmot` → `Tracker` 自动降级到 `roi_centroid` lite 版

**核心 detection 主链路在以上任意缺失下都能跑**。
