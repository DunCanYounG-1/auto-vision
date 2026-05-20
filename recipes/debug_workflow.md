# 通用调试方法

> 板端 AI 推理 90% 的问题都在"找到出错环节"。本文档给一套**统一定位法**。

---

## 1. 五段定位法

```
[训练 PyTorch] → [export ONNX] → [PC 量化转换] → [板端加载] → [板端推理 + 后处理]
     ✅              ✅              ❓              ❓             ❓
   先确认            必跑              ↓               ↓             ↓
   PT 模型正确    onnxruntime    平台模拟器        加载日志        逐张图对比
                  对比基线        / accuracy_      看是否报错       PC vs 板端
                                  analysis
```

每段产物都必须能独立验证。任何环节断了不要直接跳过。

---

## 2. 段 1：PyTorch 模型本身正确性

```python
from ultralytics import YOLO
m = YOLO('best.pt')
m.val(data='mydata/data.yaml')   # 拿到 baseline mAP
m.predict('test.jpg', save=True) # 看可视化结果
```

mAP 不达标 → 训练有问题，先解决训练。

---

## 3. 段 2：ONNX export 正确

### 3.1 检查动态轴
```python
import onnx
m = onnx.load('best.onnx')
for i in m.graph.input:
    dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
    print(i.name, dims)
# 所有维度必须 > 0，不能是 0 或带 dim_param
```

### 3.2 onnxruntime 跑通
```python
import onnxruntime as ort
import numpy as np
sess = ort.InferenceSession('best.onnx')
x = np.random.rand(1, 3, 640, 640).astype(np.float32)
out = sess.run(None, {sess.get_inputs()[0].name: x})
print([o.shape for o in out])
```

ONNX 跑不通 → export 有问题，重新 export。

### 3.3 onnxsim 简化
```bash
pip install onnxsim
onnxsim best.onnx best_sim.onnx
# 看节点数是否减少（通常 -10% 到 -30%）
```

### 3.4 Netron 可视化
打开 https://netron.app/，拖入 ONNX，肉眼检查：
- 输入名 / shape
- 输出名 / shape / 数量
- 有没有奇怪的算子（Slice、Resize、Concat 等量化敏感算子）

---

## 4. 段 3：PC 量化转换

### 4.1 nncase（K230）
- 编译时加 `dump_ir = True`，看中间结果
- 用模拟器跑：`compiler.run_simulator(...)`
- 对比 ONNX 与 kmodel 输出

### 4.2 tpu-mlir（MaixCAM）
```bash
# 转换后跑 test
model_runner --input test.npz --model model.mlir --output test_top.npz
model_runner --input test.npz --model out.cvimodel --output test_int8.npz
# 然后对比 test_top 和 test_int8 的差异
```

### 4.3 rknn-toolkit2 精度分析（RK3588 必跑）
```python
rknn.accuracy_analysis(inputs=['test.jpg'], output_dir='acc_check')
# 输出每层 cos sim、euc dist 报告
```

### 4.4 pulsar2（MaixCAM2）
转换日志会自带 `precision_analysis` 报告，看每层 cos sim。

---

## 5. 段 4：板端加载

### 5.1 K230 / CanMV
```python
import nncase_runtime as nn
kpu = nn.kpu()
try:
    kpu.load_kmodel("/sdcard/model.kmodel")
    print("OK")
except Exception as e:
    print(f"FAIL: {e}")
```

常见错误：`model version mismatch` → nncase 转换版本与固件不匹配。

### 5.2 MaixCAM / MaixPy
```python
from maix import nn
try:
    m = nn.NN(model="/root/model.mud")
    print(m.inputs_info())
except Exception as e:
    print(f"FAIL: {e}")
```

### 5.3 RK3588
```python
from rknnlite.api import RKNNLite
rknn = RKNNLite()
ret = rknn.load_rknn('model.rknn')
print('load:', ret)
ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
print('init:', ret)
print('sdk_version:', rknn.get_sdk_version())
```

常见错误：`E RKNN: Invalid model` → rknn-toolkit2 与板端 librknnrt.so 版本错配。

### 5.4 Jetson TensorRT
```python
import tensorrt as trt
logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)
with open('best.engine', 'rb') as f:
    engine = runtime.deserialize_cuda_engine(f.read())
print('inputs:', [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)])
```

常见错误：`engine 跨机器不通用` → 必须在目标机重新生成。

---

## 6. 段 5：板端推理 + 后处理

### 6.1 一帧固定图对比 PC vs 板端
```python
# PC（用 ONNX 当 ground truth）
import onnxruntime as ort, numpy as np, cv2
img = cv2.imread('test.jpg')
img = cv2.resize(img, (640, 640))
x = img.transpose(2,0,1).astype(np.float32) / 255
x = x[None]
sess = ort.InferenceSession('best.onnx')
pc_out = sess.run(None, {sess.get_inputs()[0].name: x})

# 板端跑同一张图（用 templates\<target>_yolo\test_one_image.py）
# 然后逐元素对比 cos sim
```

cos sim < 0.95 → 量化精度损失大 → 看 `recipes\quantization.md`

### 6.2 后处理常见问题
- **YOLO11 的 3 输出 vs 1 输出**：RKNN 优化版输出 3 个 tensor，原版 1 个。后处理代码要对应
- **anchor / stride**：YOLOv5 有 anchor，YOLOv8/11 anchor-free
- **预处理 BGR vs RGB**：OpenCV 读 BGR，模型一般要 RGB
- **letterbox / 直接 resize**：影响检测框位置

---

## 7. 工具箱

| 工具 | 用途 |
|---|---|
| **Netron** https://netron.app/ | 看任何模型结构 |
| **polygraphy** | TRT engine 精度对比、形状推导 |
| **onnxsim** | 简化 ONNX |
| **rknn.accuracy_analysis()** | RK3588 逐层精度 |
| **pulsar2 precision_analysis** | MaixCAM2 逐层 cos sim |
| **jtop** | Jetson 实时性能 |
| `cat /sys/kernel/debug/rknpu/load` | RK3588 NPU 利用率 |

---

## 8. 远程板端 Python 调试技巧

通过 ssh-skill 启动板端 Python REPL：
```bash
python ~/.claude/skills/ssh-skill/scripts/ssh_execute.py rk3588-lab \
    "python3 -i -c 'from rknnlite.api import RKNNLite; rknn=RKNNLite(); ...'"
```

或开 SSH tunnel 跑 Jupyter / VS Code Remote：
```bash
python ~/.claude/skills/ssh-skill/scripts/ssh_tunnel.py start rk3588-lab \
    --remote-port 8888 --local-port 8888
```

---

## 9. 一句话总结

> **不要跳段定位**：每段都验证完再走下一段。
> 90% 板端"跑不通"的问题，根因都能在 PC 端就发现。
