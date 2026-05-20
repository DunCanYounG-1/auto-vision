# 量化校准实操

> 量化（INT8 / INT4）是边缘部署的必经之路。本文档解决"为什么我量化后精度爆掉"。

---

## 1. 什么是 PTQ（Post-Training Quantization）

直接用浮点模型 + 一批校准图，统计每层 activation 分布，算出 scale / zero_point，把权重和激活值都压成 INT8。

**4 平台都默认走 PTQ**，因为 QAT（量化感知训练）成本高。

---

## 2. 必备：高质量校准集

### 2.1 校准集的"高质量"是什么意思？
- **场景代表性**：与实际部署环境分布一致（光照 / 角度 / 距离）
- **类别覆盖**：每类至少 5-10 张
- **数量**：50 起步，**200-500 最稳**，超过 1000 收益递减
- **不需要标注**：只需要图本身

### 2.2 怎么准备
```bash
# 方法 A：从训练集 val 子集采样
python -c "
import random, shutil, pathlib
src = pathlib.Path('mydata/images/val')
dst = pathlib.Path('data/calib'); dst.mkdir(exist_ok=True)
imgs = list(src.glob('*.jpg'))
random.shuffle(imgs)
for p in imgs[:300]:
    shutil.copy(p, dst)
"

# 方法 B：用真实部署环境的视频抓帧（最准）
ffmpeg -i video.mp4 -vf fps=1 data/calib/frame_%04d.jpg
```

### 2.3 校准集 ≠ 测试集
- 校准集：参与 PTQ scale 计算
- 测试集：评估量化后 mAP
- **不能共用！**

---

## 3. 各平台量化命令

### 3.1 K230 (nncase)
```python
import nncase
compile_options = nncase.CompileOptions()
compile_options.target = "k230"
compile_options.preprocess = True
compile_options.input_type = "uint8"
compile_options.input_shape = [1, 3, 320, 320]
compile_options.mean = [0, 0, 0]
compile_options.std = [255, 255, 255]

ptq = nncase.PTQTensorOptions()
ptq.samples_count = 200
ptq.calibrate_method = "NoClip"   # 也可 "Kld" / "Cle"
ptq.quant_type = "uint8"
ptq.set_tensor_data([img_array_uint8 for img in calib_imgs])

compiler = nncase.Compiler(compile_options)
compiler.import_onnx(...)
compiler.use_ptq(ptq)
compiler.compile()
compiler.gencode_tobytes()  # 输出 kmodel
```

`calibrate_method` 三选一对比：
- `NoClip` - 最简单，速度快，YOLO 系列一般够
- `Kld` - KL 散度，精度更好但慢
- `Cle` - Cross-Layer Equalization，对深层网络更稳

### 3.2 MaixCAM (tpu-mlir)
```bash
# 在 Docker sophgo/tpuc_dev:v3.2 内
run_calibration model.mlir \
    --dataset data/calib/ \
    --input_num 200 \
    --tune_num 5 \                    # 自动调优次数
    -o model.cali_table

model_deploy --mlir model.mlir \
    --quantize INT8 \
    --calibration_table model.cali_table \
    --chip cv181x \
    --model out.cvimodel
```

### 3.3 MaixCAM2 (pulsar2)
```json
{
  "quant": {
    "calibration_dataset": "calib.tar",
    "calibration_size": 200,
    "calibration_method": "MinMax",   // 或 "KLD"
    "precision_analysis": true        // 自动分析每层精度损失
  }
}
```
```bash
pulsar2 build --config config.json --input model.onnx --output_dir out --target AX620E
```
跑完会在 `out\quant\` 下生成精度分析报告。

### 3.4 RK3588 (rknn-toolkit2)
```python
from rknn.api import RKNN
rknn = RKNN(verbose=True)
rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform="rk3588",
    quantized_dtype="asymmetric_quantized-8",     # 默认 INT8
    quantized_algorithm="normal",                 # normal / mmse / kl_divergence
    quantized_method="channel",                   # channel / layer
)
rknn.load_onnx(model="best.onnx")
rknn.build(do_quantization=True, dataset="calib_list.txt")
# calib_list.txt 每行一张图路径
rknn.accuracy_analysis(inputs=["test.jpg"], output_dir="acc_check")  # 每层精度分析
rknn.export_rknn("out.rknn")
```

`quantized_algorithm` 三选一：
- `normal` - 默认，速度快
- `mmse` - Minimum Mean Square Error，精度更好但慢 ~10×
- `kl_divergence` - 中等

### 3.5 Jetson (TensorRT)
**TRT 10.x + YOLO INT8 有兼容问题，默认走 FP16。**
若一定要 INT8：
```bash
# Step 1：准备校准集 list
ls data/calib/*.jpg > calib.txt

# Step 2：用 polygraphy 或自写 IInt8EntropyCalibrator2
# 参考 https://github.com/NVIDIA/TensorRT/tree/main/samples/python/efficientnet
trtexec --onnx=best.onnx --saveEngine=best_int8.engine --int8 \
    --calib=calib.cache --workspace=2048
```

---

## 4. 精度验证（最重要）

### 4.1 PC 端 ONNX 基线
```python
from ultralytics import YOLO
m = YOLO('best.onnx')
metrics = m.val(data='mydata/data.yaml')
print(f"FP32 baseline mAP50-95: {metrics.box.map:.4f}")
```

### 4.2 板端 INT8 模型
直接在板上跑同样的 val 集，比较 mAP。

### 4.3 可接受范围

| 模型 | 量化后掉点（mAP50-95） |
|---|---|
| YOLO11n / YOLOv8n | < 1.5% 正常，> 3% 异常 |
| YOLO11s / 11m | < 1% 正常，> 2% 异常 |
| ResNet / MobileNet 分类 | < 0.5% top-1 |

**> 3% 必须排查**（见下"常见问题"）。

---

## 5. 常见问题：量化后精度爆掉

### 5.1 校准集太少 / 偏差大
- 200 张 ✗，500 张 ✓
- 全是白天图，但部署在夜间 ✗
- **修复**：扩充校准集到真实分布

### 5.2 输入预处理不一致
- 训练时 BGR / 部署时 RGB
- 训练时 /255 归一化 / 转换时 mean=0, std=255 漏配
- **修复**：检查 `mean / std / pixel_format` 与训练严格对齐

### 5.3 模型本身有大动态范围层
- 如 LayerNorm / Softmax 后接大数值
- **修复**：换算法（rknn `quantized_algorithm=mmse`）或部分层 FP16

### 5.4 后处理逻辑量化错位
- YOLO 的 sigmoid / NMS 在 NPU 上掉精度
- **修复**：后处理在 CPU 跑（rknn_model_zoo 默认就这样做）

### 5.5 用了不该量化的算子
- 部分平台量化 LayerNorm 不准
- **修复**：用混合精度，让某些层保持 FP16
  - RKNN：`hybrid_quantization` API
  - pulsar2：`mixed_precision` 配置
  - nncase：暂不支持，整个模型 INT8

---

## 6. 高级：混合精度

部分平台支持"敏感层走 FP16，其他 INT8"。

### 6.1 RK3588 hybrid quantization
```python
rknn.hybrid_quantization_step1(...)   # 自动分析哪些层敏感
# 编辑 model.quantization.cfg 调整
rknn.hybrid_quantization_step2(...)
```

### 6.2 pulsar2 mixed_precision
配置文件指定哪些层 FP16：
```json
{
  "quant": {
    "layer_configs": [
      {"layer_name": "/model.23/Sigmoid", "data_type": "FP16"}
    ]
  }
}
```

### 6.3 TensorRT
最灵活，可逐层指定。参考 `polygraphy convert` 或 `IBuilderConfig.set_layer_precision()`。

---

## 7. 一句话总结

> **量化掉点 = 校准集不够好 + 预处理不一致 + 后处理位置错**。
> 90% 的问题靠"扩充校准集到 500 张真实场景图"就解决了。
