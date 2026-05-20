# 4 平台算子兼容速查

> **last_verified: 2026-05-20**（工具链升级后请更新此日期）
> 用于**模型转换报错前**的预检。不打算穷举，只列**踩坑最多**的算子和**已知不支持/需替换**的清单。
> 完整列表请查上游官方文档。

---

## 1. K230 nncase（KPU 算子）

### 1.1 完整算子列表
官方权威：https://github.com/kendryte/nncase/blob/master/docs/op_support.md

### 1.2 常见不支持 / 需替换

| 算子 | 状态 | 替换方案 |
|---|---|---|
| `LayerNorm` | ❌ KPU 不支持 | 走 CPU 算子（自动回退，速度慢） |
| `GroupNorm` | ❌ | 同上 |
| `GELU`（精确版） | ⚠️ 仅近似 | export 时用 `act=ReLU` 或 `SiLU` |
| 动态 shape | ❌ | 必须固定 `imgsz`（如 320/640） |
| `nn.LSTM` / `GRU` | ❌ | 拆成 MatMul + ElementWise |
| `Resize` 模式 `cubic` | ❌ | 改 `bilinear` 或 `nearest` |
| `ScatterND` | ⚠️ 部分支持 | 视版本 |
| `Topk` | ❌ KPU | 走 CPU，YOLO 后处理在 CPU |

### 1.3 输入格式约束
- 输入 dtype：仅 `uint8` / `float32`
- Layout：`NCHW` 固定
- BatchSize：**必须 = 1**
- `imgsz` 必须是 32 的倍数（YOLO 系列）

---

## 2. MaixCAM（tpu-mlir / cvimodel）

### 2.1 完整文档
https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam.html#%E6%94%AF%E6%8C%81%E7%9A%84%E7%AE%97%E5%AD%90

### 2.2 已知不支持

| 算子 | 状态 | 替换方案 |
|---|---|---|
| 动态 batch | ❌ | 固定 batch=1 |
| `Resize` `cubic` | ❌ | 改 `bilinear` |
| `Pad` 反射模式 | ⚠️ | 改 `constant` |
| 自定义 op | ❌ | 转换前展开 |
| YOLOv8 默认 `Sigmoid+Mul` 后处理 | ⚠️ | 用 Sipeed 的修改版 export |

### 2.3 标准转换流程
```bash
# Docker 内（避免依赖污染）
docker run -it --rm -v $PWD:/workspace sophgo/tpuc_dev:v3.2
# 容器内
model_transform --model_def yolo11n.onnx --input_shapes [[1,3,320,320]] --mean 0.0,0.0,0.0 --scale 0.0039216,0.0039216,0.0039216 --pixel_format rgb --output_names ...
model_deploy --quantize INT8 --calibration_table xx.cali_table --chip cv181x --model yolo11n.cvimodel
```

---

## 3. MaixCAM2（pulsar2 / axmodel）

### 3.1 完整算子列表
https://pulsar2-docs.readthedocs.io/zh/latest/appendix/op_support.html
（按 **AX620E 平台**部分查阅）

### 3.2 已知坑

| 算子 | 状态 | 备注 |
|---|---|---|
| `LayerNorm` | ✅ | AX620E NPU 已支持 |
| `MultiHeadAttention` | ✅ | 适合 Transformer |
| `Resize` `nearest` | ✅ | |
| `Resize` `bilinear` half-pixel | ⚠️ | 部分版本不准 |
| 动态 shape | ❌ | 固定 shape |
| INT8 + FP16 混合 | ✅ | pulsar2 自动决策 |

### 3.3 双模型导出
- MaixCAM2 同时生成 `_npu.axmodel`（纯 NPU）和 `_vnpu.axmodel`（虚拟 NPU 兼容路径）
- MUD 文件里 `model_npu=` 与 `model_vnpu=` 各填一个

---

## 4. RK3588 / RK3576（rknn-toolkit2）

### 4.1 完整算子列表
https://github.com/airockchip/rknn-toolkit2/blob/master/doc/05_RKNN_Compiler_Support_Operator_List_V2.3.0.pdf

### 4.2 已知不支持 / 部分支持

| 算子 | RK3588 | 备注 |
|---|---|---|
| `LayerNorm` | ✅ 2.3+ | 老版本不支持 |
| `GELU` | ✅ | |
| `MultiHeadAttention` | ✅ | |
| 动态 shape | ⚠️ | 支持有限，建议固定 |
| `Resize` `cubic` | ❌ | 改 `bilinear` |
| `Topk` k>1024 | ❌ | YOLO 后处理走 CPU |
| `NonMaxSuppression` | ❌ | NMS 必须在 CPU |
| FP16 输入 | ✅ | |
| INT8 输入 | ✅ 需 PTQ 校准 | |

### 4.3 已知"YOLO 后处理优化"约定
rknn_model_zoo 官方建议**修改 YOLO export**，让模型输出 3 个分支（box / conf / class）而非合并：
```
# 原 YOLO11 输出：[1, 84, 8400]
# 优化后：[1, 64, 80, 80] + [1, 80, 80, 80] + [1, 1, 80, 80] × 3 尺度
```
原因：避免 NMS / Sigmoid 在 NPU 上效率低。
具体见 https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolo11

---

## 5. Jetson Orin Nano Super（TensorRT 10.x）

### 5.1 完整算子列表
https://docs.nvidia.com/deeplearning/tensorrt/operators/docs/

### 5.2 实际限制（TRT 10.x on JetPack 6.x）

| 算子 | 状态 | 备注 |
|---|---|---|
| 几乎所有 ONNX op | ✅ FP16/FP32 | |
| INT8 量化 | ⚠️ **YOLO 系列有问题** | 默认走 FP16 |
| 动态 shape | ✅ | 用 `--minShapes/--optShapes/--maxShapes` |
| `EfficientNMS_TRT` | ✅ 插件 | DeepStream-Yolo 默认带 |
| 自定义 op | ✅ | 写 plugin |
| `RoiAlign` | ✅ | |

### 5.3 推荐 export 路径
```bash
# 方案 A：Ultralytics 一键
yolo export model=yolo11n.pt format=engine half=True device=0 imgsz=640

# 方案 B：trtexec（控制更细）
yolo export model=yolo11n.pt format=onnx opset=12
trtexec --onnx=yolo11n.onnx --saveEngine=yolo11n.engine --fp16
```

---

## 6. 4 平台共同规则（避免转换前 90% 报错）

### 6.1 ONNX 准备
1. **导出时关闭训练态**：`model.eval()` 后再 export
2. **opset = 12**（4 平台都兼容；高 opset 在 nncase / tpu-mlir 上可能出问题）
3. **必跑 onnxsim**：`onnxsim model.onnx model.sim.onnx`
4. **检查动态轴**：用 Netron 看输入/输出 shape 是否都是固定数字，不是 `?` 或 `batch`
5. **batch=1 固定**：embedded 平台都不支持动态 batch

### 6.2 PyTorch export 模板
```python
import torch
model.eval()
dummy = torch.zeros(1, 3, 640, 640)
torch.onnx.export(
    model, dummy, "model.onnx",
    opset_version=12,
    do_constant_folding=True,
    input_names=["images"],
    output_names=["output0"],
    dynamic_axes=None,           # 固定形状
)
```

### 6.3 Ultralytics 一键 export（推荐）
```bash
yolo export model=yolo11n.pt format=onnx opset=12 simplify=True imgsz=640 dynamic=False
```

### 6.4 转换前自检脚本
```python
import onnx, onnxsim
m = onnx.load("yolo11n.onnx")
onnx.checker.check_model(m)
print("Inputs:", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("Outputs:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
# 所有 dim_value 必须 > 0，否则是动态轴，要在 export 时锁死
```
