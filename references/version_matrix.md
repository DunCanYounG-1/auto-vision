# SDK / 工具链 / 固件版本对应矩阵

> **last_verified: 2026-05-20**（工具链升级后请更新此日期）
> **核心痛点**：每个平台都有"转换器版本 ≠ 板端 runtime 版本 → 模型加载失败"的坑。
> 本文档维护**已验证可用**的版本组合。基线时间：**2026-05**。

---

## 1. K230 / CanMV

### 1.1 关键依赖
- **nncase**（转换器）必须与板端 **KPU runtime / CanMV 固件**版本严格对应
- 错配的典型表现：板端加载 kmodel 时报 `model version mismatch` 或直接 crash

### 1.2 版本组合表

| nncase | nncase-kpu | K230 SDK | CanMV 固件 | 备注 |
|---|---|---|---|---|
| 2.10.0 (2025-08) | 2.10.0 | v2.0+ | v1.4+ | **最新推荐** |
| 2.9.0 | 2.9.0 | v1.9 | v1.3 | 兼容 YOLO11 |
| 2.8.x | 2.8.x | v1.7-v1.8 | v1.2 | YOLOv8 主流 |
| 2.4.x | 2.4.x | v1.5 以下 | v1.0 | 老固件，YOLOv5 |

### 1.3 安装
```bash
# Linux Python 3.8/3.9/3.10（仅这三个版本）
sudo apt-get install -y dotnet-sdk-7.0
pip install nncase==2.10.0
# nncase-kpu wheel 必须从 release 页下载
wget https://github.com/kendryte/nncase/releases/download/v2.10.0/nncase_kpu-2.10.0-py2.py3-none-manylinux_2_24_x86_64.whl
pip install nncase_kpu-2.10.0-py2.py3-none-manylinux_2_24_x86_64.whl
pip install onnx onnxsim onnxruntime
```

### 1.4 排查脚本
```bash
python -c "import nncase; print(nncase.__version__)"
# 板端
canmv -V        # CanMV 固件版本
cat /etc/kendryte_version
```

---

## 2. MaixCAM 系列

### 2.1 设备识别
- **MaixCAM / MaixCAM-Pro**：底层是算丰 SG2002（早期）或 K230，但**固件统一走 cvimodel**
- **MaixCAM2**：底层是爱芯 AX620E，固件走 axmodel
- 在板上跑：`maixpy --version` 或 `cat /etc/maix_version`

### 2.2 模型格式与转换器

| 设备 | 模型格式 | 转换器 | 转换器获取方式 |
|---|---|---|---|
| MaixCAM / MaixCAM-Pro | `.cvimodel` + `.mud` | tpu-mlir | `docker pull sophgo/tpuc_dev:v3.2` |
| MaixCAM2 | `.axmodel` + `.mud` | pulsar2 | `docker pull pulsar2:3.0`（爱芯官方提供） |

### 2.3 MaixPy 固件与 nn API 兼容性

| MaixPy 版本 | YOLOv5 | YOLOv8 | YOLO11 | 备注 |
|---|---|---|---|---|
| ≥ 4.7.0 | ✅ | ✅ | ✅ | **建议升级到此版本** |
| 4.3.0 - 4.6.x | ✅ | ✅ | ❌ | 仅 YOLOv8 |
| < 4.3.0 | ✅ | ❌ | ❌ | 老固件，建议刷新 |

### 2.4 升级 MaixPy
- MaixVision IDE → 在线升级
- 或 GitHub Releases：https://github.com/sipeed/MaixPy/releases

---

## 3. RK3588 / RK3576 / RK3568

### 3.1 关键依赖
- **rknn-toolkit2**（PC 上转换，x86 Linux 限定）必须与板端 **librknnrt.so** 版本对应

### 3.2 版本组合表

| rknn-toolkit2 | librknnrt.so | rknn_model_zoo | Ultralytics export | 备注 |
|---|---|---|---|---|
| 2.3.x (2025) | 2.3.x | 最新 main | ✅ 直接支持 | **当前推荐** |
| 2.2.x | 2.2.x | 同版本 tag | ✅ | YOLO11 OK |
| 2.0.x | 2.0.x | 同版本 tag | ⚠️ 需手动 | 老项目维持用 |
| 1.6.x | 1.6.x | 同版本 tag | ❌ | 不建议新项目 |

### 3.3 安装（x86 Linux PC，Ubuntu 20.04 / 22.04）
```bash
# Python 3.8 / 3.10 / 3.11
git clone https://github.com/airockchip/rknn-toolkit2
cd rknn-toolkit2/rknn-toolkit2/packages
pip install rknn_toolkit2-2.3.0-cp310-cp310-linux_x86_64.whl
```

### 3.4 板端运行时（板上）
```bash
# 升级 librknnrt.so（Ubuntu 板端镜像）
sudo apt update && sudo apt install -y rknpu2-rk3588 python3-rknnlite2
# 或手动放置
sudo cp librknnrt.so /usr/lib/
```

### 3.5 排查
```bash
# 板端
cat /sys/kernel/debug/rknpu/version    # NPU 驱动版本
strings /usr/lib/librknnrt.so | grep "librknnrt version"
python3 -c "from rknnlite.api import RKNNLite; print(RKNNLite().get_sdk_version())"
```

---

## 4. Jetson Orin Nano Super 8GB

### 4.1 关键依赖
- **JetPack 版本**绑定 **CUDA / cuDNN / TensorRT** 版本
- 不可单独升级 TensorRT，必须整套 JetPack 升级

### 4.2 版本组合表

| JetPack | L4T | CUDA | cuDNN | TensorRT | Python | 备注 |
|---|---|---|---|---|---|---|
| **6.2** | 36.4 | 12.6 | 9.x | **10.7** | 3.10 | **Orin Nano Super 推荐** |
| 6.1 | 36.4 | 12.6 | 9.x | 10.3 | 3.10 | 已验证 |
| 6.0 | 36.3 | 12.2 | 8.9 | 8.6 | 3.10 | 仅 dev preview |
| 5.1.3 | 35.5 | 11.4 | 8.6 | 8.5 | 3.8 | Orin Nano 标准版可用 |

### 4.3 Orin Nano Super 升级路径
- 普通 Orin Nano 用户可通过 JetPack 6.1+ **软件升级**获得 67 TOPS 性能
- SDK Manager: https://developer.nvidia.com/sdk-manager
- 或 SD 镜像直接刷 https://developer.nvidia.com/embedded/jetpack-sdk-62

### 4.4 TensorRT 10.x 已知问题（重要）
- **INT8 在 YOLO 系列上有兼容问题**（某些后处理算子崩）
- 默认走 **FP16**，性能差距不大但稳定
- 真需要 INT8：参考 https://docs.ultralytics.com/integrations/tensorrt/，并准备 ≥ 500 张校准图
- DeepStream-Yolo 已对 JP6 适配，仅 FP16/FP32 可靠

### 4.5 排查
```bash
sudo apt show nvidia-jetpack
cat /etc/nv_tegra_release
nvcc --version
python3 -c "import tensorrt; print(tensorrt.__version__)"
jtop                                # 实时性能监控（pip install jetson-stats）
```

---

## 5. Ultralytics 版本

| ultralytics | Python | 注意事项 |
|---|---|---|
| ≥ 8.3.0 | 3.8 - 3.12 | YOLO11 完整支持 |
| ≥ 8.2.0 | 3.8 - 3.12 | YOLO11 初支持 |
| 8.0.x | 3.8 - 3.11 | 仅 YOLOv8 |

```bash
pip install -U ultralytics
yolo version
```

---

## 6. PC 端通用基础环境

| 工具 | 版本 | 用途 |
|---|---|---|
| Python | 3.10（最稳） | 4 平台都兼容 |
| PyTorch | 2.1+ | 训练 |
| onnx | 1.15+ | 中间格式 |
| onnxsim | 0.4+ | 简化 ONNX，转换前必跑 |
| onnxruntime | 1.16+ | PC 基线对比 |
| paramiko | 3.x | SSH 部署 |
| docker | 24+ | 转换器容器化 |

---

## 7. 一键自检命令

把下面命令保存为 `env_check.sh`，能跑通的部分即为可用环境：

```bash
echo "=== Python ==="; python --version
echo "=== PyTorch ==="; python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
echo "=== ONNX ==="; python -c "import onnx, onnxsim; print(onnx.__version__, onnxsim.__version__)"
echo "=== Ultralytics ==="; yolo version 2>&1 | head -1
echo "=== nncase ==="; python -c "import nncase; print(nncase.__version__)" 2>&1
echo "=== rknn-toolkit2 ==="; python -c "from rknn.api import RKNN; print(RKNN().get_sdk_version())" 2>&1
echo "=== TensorRT ==="; python -c "import tensorrt; print(tensorrt.__version__)" 2>&1
echo "=== Docker ==="; docker --version
```

或直接运行 `scripts\env_check.py --target <平台>`。
