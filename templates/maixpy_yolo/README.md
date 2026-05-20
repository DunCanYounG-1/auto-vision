# MaixPy YOLO 脚手架（MaixCAM / Pro / 2 通用）

> MaixPy v4 ≥ 4.7.0 上跑 YOLO11n。**5 分钟从空板到看到检测框**。

---

## 文件清单

```
maixpy_yolo\
├── README.md
├── main.py             板端主程序（CPython）
├── model\              放 .mud + 模型文件
│   ├── yolo11n.mud     模型描述文件（INI 格式）
│   ├── yolo11n.cvimodel  （MaixCAM / Pro 用）
│   └── yolo11n.axmodel   （MaixCAM2 用）
└── train.md            训练 + 转换索引
```

模型文件需要你自己转换或从 MaixHub 下载。

---

## 步骤 1：获取模型

**最省事方案**：上 https://maixhub.com/model/zoo 找现成 YOLO11，下载 MUD 包

**或自训**：参考 `train.md`

---

## 步骤 2：上板部署

```bash
# 一次性注册（找到板子 IP，MaixVision 显示）
python ..\..\scripts\detect.py --host 192.168.1.20 --user root --password root \
    --register-as maixcam2-lab

# 部署
python ..\..\scripts\deploy.py --alias maixcam2-lab \
    --src .\ --remote /root/yolo\
```

---

## 步骤 3：运行

### 方法 A：SSH
```bash
python ~\.claude\skills\ssh-skill\scripts\ssh_execute.py maixcam2-lab \
    "cd /root/yolo && python3 main.py"
```

### 方法 B：MaixVision IDE
- 在 MaixVision 中打开 main.py，点运行
- 屏幕看检测框，IDE 看日志

---

## main.py 核心

完全用 MaixPy v4 高层 API，**一行加载，自动跨设备**：

```python
from maix import nn, camera, display, image, time

# 一行加载，MUD 内部封装平台差异
detector = nn.YOLO11(model="model/yolo11n.mud")

cam = camera.Camera(detector.input_width(), detector.input_height(),
                    detector.input_format())
disp = display.Display()

while True:
    img = cam.read()
    objs = detector.detect(img, conf_th=0.5, iou_th=0.45)
    for o in objs:
        img.draw_rect(o.x, o.y, o.w, o.h, color=image.COLOR_RED, thickness=2)
        img.draw_string(o.x, o.y, f"{detector.labels[o.class_id]}:{o.score:.2f}",
                        color=image.COLOR_RED)
    disp.show(img)
```

---

## 性能参考

| 设备 | 模型 | imgsz | FPS |
|---|---|---|---|
| MaixCAM | yolo11n | 320×224 | 30 |
| MaixCAM-Pro | yolo11n | 320×224 | 40 |
| **MaixCAM2** | yolo11n | 640×480 | **90+** |

---

## 参考

- MaixPy Wiki：https://wiki.sipeed.com/maixpy/
- MUD 文档：https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam.html
- 自定义训练：https://wiki.sipeed.com/maixpy/doc/zh/vision/customize_model_yolov8.html

---

## 常见问题

参见 `..\..\knowledge\errors.md` 的 MaixCAM 章节。
