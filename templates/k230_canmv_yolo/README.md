# K230 CanMV YOLO 脚手架

> 在 K230 / CanMV-K230 上跑 YOLO11n 检测的最小可跑工程。
> **5 分钟从空板到看到检测框**。

---

## 文件清单

```
k230_canmv_yolo\
├── README.md           本文件
├── main.py             板端 CanMV 推理脚本（MicroPython）
├── postprocess.py      YOLO 后处理（CPU 部分）
├── labels.txt          类别名
└── train.md            训练 + 转换链接索引
```

模型文件 `yolo11n.kmodel` **不在本目录**，需要你自己转换或下载预转模型。

---

## 步骤 1：获取 kmodel

**方案 A（推荐 - 用官方预转模型先跑通）**
```bash
# 下载官方 YOLO 转换包，含 yolo11n.kmodel 预转 + 转换脚本
wget https://kendryte-download.canaan-creative.com/developer/k230/yolo_files/test_yolo11.zip
unzip test_yolo11.zip
# 找到里面的 yolo11n.kmodel 直接用
```

**方案 B（自训）**
参考 `train.md` 走完整链：
```
yolo train → yolo export onnx → nncase compile → yolo11n.kmodel
```
也可以用本 skill 的 `scripts\convert.py --target k230`。

---

## 步骤 2：板端准备

1. CanMV 固件刷到 K230：https://kendryte-download.canaan-creative.com/k230/
2. SD 卡格式化为 FAT32，把以下文件复制到 `/sdcard/`：
   - `yolo11n.kmodel`
   - `main.py`、`postprocess.py`、`labels.txt`
3. 上电，K230 自动加载 SD 卡上的 `main.py`

---

## 步骤 3：调试与运行

### USB 串口 / MaixVision IDE
- 默认串口 `/dev/ttyUSB0` 或 `COMx` @ 115200
- 用 MaixVision IDE / CanMV IDE 打开 main.py，点击运行
- 显示屏看检测框；同时 USB 串口能看 FPS 日志

### 直接 REPL
```python
exec(open('/sdcard/main.py').read())
```

---

## 文件：main.py

见同目录 main.py。核心：

```python
import nncase_runtime as nn
import ulab.numpy as np
from media.camera import *
from media.display import *

# 加载 kmodel
kpu = nn.kpu()
kpu.load_kmodel("/sdcard/yolo11n.kmodel")

# 摄像头 + 显示
sensor.reset()
sensor.set_framesize(width=640, height=480)
sensor.run()
Display.init(Display.LT9611, to_ide=True)

# 主循环
while True:
    img = sensor.snapshot()
    # 预处理 → 推理 → 后处理 → 画框
    ...
    Display.show_image(img)
```

---

## 步骤 4：性能调优

| 调优点 | 提升 |
|---|---|
| imgsz 从 640 → 320 | FPS ×4 |
| 模型从 yolo11n → yolo11s | 精度更高但 FPS 减半 |
| 后处理写 C | FPS +20-30% |
| conf_thres 0.25 → 0.4 | NMS 输入少，FPS +5% |

---

## 参考资料

- 官方 YOLO Battle 教程：https://www.kendryte.com/k230_canmv/en/main/example/ai/YOLO_Battle.html
- CanMV K230 主文档：https://www.kendryte.com/k230_canmv/
- nncase 转换 notebook：https://github.com/kendryte/nncase/blob/master/examples/user_guide/k230_simulate-ZH.ipynb

---

## 常见问题

参见 `..\..\knowledge\errors.md` 的 K230 章节。
