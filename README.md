# auto-vision

> 边缘 AI 视觉模块统一开发框架 —— 一套配方覆盖 5 个主流边缘平台，从训练到上板的全流程脚手架。

**核心原则**：复用 > 改良 > 自研。最大化复用 Ultralytics、官方 model zoo、上游 SDK，自己只写胶水层。

## 支持平台

| 平台 | 上层 API | 转换工具链 | 模型格式 |
|---|---|---|---|
| **K230 裸 SDK** | CanMV-MicroPython / Linux C | `nncase` ≥ 2.9 | `.kmodel` |
| **MaixCAM / MaixCAM-Pro** | MaixPy v4 / MaixCDK | `tpu-mlir` (Docker) | `.cvimodel` |
| **MaixCAM2** | MaixPy v4 / MaixCDK | `pulsar2` (Docker) | `.axmodel` |
| **RK3588 / RK3576** | rknn-toolkit-lite2 / rknpu2 | `rknn-toolkit2` ≥ 2.3 | `.rknn` |
| **Jetson Orin Nano Super 8GB** | PyTorch + TensorRT / DeepStream | `trtexec` / ultralytics | `.engine` |

## 能力概览

- **模型转换**：ONNX → kmodel / cvimodel / axmodel / rknn / engine，封装二段式转换，`scripts/convert.py` 统一前端
- **量化**：INT8 PTQ 校准 / FP16，精度对比报告
- **部署**：SSH（经 ssh-skill）/ 串口 / SD 卡上板
- **自适应调度**：三层引擎（硬件画像 → 任务策略 → 实测 tune），运行时 FPS/温度自适应 imgsz/跳帧/ROI
- **经典 CV**：18 模块 60+ 算法（IPM 逆透视、车道线、ArUco、HDR、光流、立体视觉、标定、配准等）
- **深度模型**：YOLO11/v8/v5 检测、分类、分割、姿态、人脸、OCR(PP-OCR)、多目标跟踪(BoxMOT)
- **运维**：benchmark、OTA、远程日志、模型加密

## 标准工作流（5 步）

```
[1] 平台探测 → [2] 环境检查 → [3] 模型转换 → [4] 部署上板 → [5] 板端验证
   detect.py    env_check.py    convert.py     deploy.py      camera_probe.py
                                                              benchmark.py
```

```bash
# 一次性注册板子（同时探测 + 写入 ssh-skill 别名）
python scripts/detect.py --host 192.168.1.30 --user rock --password rock --register-as rk3588-lab

# 之后所有操作只用别名
python scripts/env_check.py --target rk3588
python scripts/convert.py  --target rk3588 --onnx yolo11n.onnx --calib data/calib/
python scripts/deploy.py   --alias rk3588-lab --model yolo11n.rknn --remote /home/rock/
python scripts/benchmark.py --alias rk3588-lab --target rk3588 --model /home/rock/yolo11n.rknn
```

## 目录结构

```
auto-vision/
├── SKILL.md           完整使用手册（先读这个）
├── algo/              视觉算法插件（对齐 supervision.Detections）
│   └── cv_classical/  经典 CV 18 模块 60+ 算法
├── adapters/          平台 pipeline 翻译器（K230/MaixCAM/RK3588/Jetson）
├── policies/          自适应配置（硬件画像 + 任务策略）
├── runtime/           AdaptiveScheduler
├── tools/             离线 tuner（候选剪枝 + benchmark tune）
├── scripts/           可执行工具（detect/env_check/convert/deploy/...）
├── templates/         每平台一套脚手架（5 分钟跑通）
├── platforms/         平台专属文档
├── recipes/           高级配方（YOLO 流程 / 量化 / 调试）
├── apps/              完整闭环 demo（traffic_count / ocr_meter）
├── references/        版本矩阵 / 算子兼容 / 上游索引
└── knowledge/         报错 → 根因 → 修复
```

## 快速开始

```bash
python scripts/detect.py            # 探测手头的板子
# → 阅读 platforms/<target>.md      平台专属文档
# → 阅读 templates/<target>_yolo/   脚手架（含预转模型 + 推理脚本）
# → 阅读 recipes/yolo_workflow.md   端到端 YOLO 流程
```

详细说明见 [SKILL.md](SKILL.md)。

## 版本

- skill 版本：0.1.0
- 基线工具链（2026-05）：nncase 2.9/2.10、tpu-mlir dev、pulsar2 dev、rknn-toolkit2 2.3.x、JetPack 6.1/6.2 + TensorRT 10.x、ultralytics ≥ 8.3
