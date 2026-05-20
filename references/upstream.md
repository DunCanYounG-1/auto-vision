# 上游开源资源索引（★ 一切复用从这里开始）

> **last_verified: 2026-05-20**（每次工具链升级请更新此日期）
> **核心理念**：能直接用上游 repo 解决的问题，绝不在本 skill 里复刻代码。
> 用法：在做任何动作前先查这份索引，找到对应的官方 / 高星社区 repo，clone 之后按其 README 跑。

---

## 1. 通用前端：Ultralytics（4 平台共享）

| 资源 | URL | 说明 |
|---|---|---|
| Ultralytics 主仓库 | https://github.com/ultralytics/ultralytics | YOLOv5 / v8 / 11 / 26 训练 + 17 种 export 格式 |
| Export 文档 | https://docs.ultralytics.com/modes/export/ | 一键导出 ONNX / RKNN / TensorRT / NCNN / TFLite |
| RKNN export | https://docs.ultralytics.com/integrations/rockchip-rknn/ | RK3588/RK3576/RK3568/RK3562 直接 export |
| TensorRT export | https://docs.ultralytics.com/integrations/tensorrt/ | Jetson 平台首选路径 |
| NVIDIA Jetson 部署 | https://docs.ultralytics.com/guides/nvidia-jetson/ | Orin Nano Super 已官方覆盖 |
| DeepStream + Jetson | https://docs.ultralytics.com/guides/deepstream-nvidia-jetson/ | 多路视频流分析 |

**导出 ONNX 标准命令**（4 平台共用入口）：
```bash
yolo export model=yolo11n.pt format=onnx opset=12 simplify=True imgsz=640
```

---

## 2. K230 / CanMV 生态

| 资源 | URL | 说明 |
|---|---|---|
| nncase 主仓库 | https://github.com/kendryte/nncase | ONNX/TFLite → kmodel 编译器 |
| nncase Releases | https://github.com/kendryte/nncase/releases | **必看**，wheel 包+nncase-kpu 在这下 |
| K230 SDK | https://github.com/kendryte/k230_sdk | Linux + RT-Smart 双系统底层 |
| K230 文档 | https://github.com/kendryte/k230_docs | 开发指南、外设、AI 接口 |
| K230 训练脚本集 | https://github.com/kendryte/K230_training_scripts | YOLO/分类/分割训练+转kmodel一条龙 |
| CanMV K230 文档 | https://www.kendryte.com/k230_canmv/ | MicroPython AI 接口（aicube/aidemo） |
| YOLO Battle 教程 | https://www.kendryte.com/k230_canmv/en/main/example/ai/YOLO_Battle.html | 官方 YOLOv5/8/11 端到端示例 |
| 模型转换示例 notebook | https://github.com/kendryte/nncase/blob/master/examples/user_guide/k230_simulate-ZH.ipynb | 中文，最易上手 |
| YOLO11 转 kmodel 脚本 | https://kendryte-download.canaan-creative.com/developer/k230/yolo_files/ | 官方下载，`test_yolo11.zip` |
| DFRobot onnx2kmodel | https://github.com/DFRobot/onnx2kmodel | 第三方 GUI 工具 |

---

## 3. MaixCAM 系列（Sipeed）

| 资源 | URL | 说明 |
|---|---|---|
| MaixPy 主仓库 | https://github.com/sipeed/MaixPy | Python 框架，含 MaixCAM / Pro / 2 |
| MaixCDK | https://github.com/sipeed/MaixCDK | C/C++ SDK，API 与 MaixPy 对齐 |
| MaixPy Wiki | https://wiki.sipeed.com/maixpy/ | 在线文档，**主要参考** |
| MaixCAM 模型转换文档 | https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam.html | ONNX → cvimodel（tpu-mlir） |
| MaixCAM2 模型转换文档 | https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam2.html | ONNX → axmodel（pulsar2） |
| 自定义 YOLO 训练 | https://wiki.sipeed.com/maixpy/doc/zh/vision/customize_model_yolov8.html | 离线训练 + 转换 |
| MaixHub 模型库 | https://maixhub.com/model/zoo | 共享 YOLO/分类/检测模型 |
| MaixHub 在线训练 | https://maixhub.com/train | 上传数据 → 一键训练并下载 MUD |
| tpu-mlir | https://github.com/sophgo/tpu-mlir | MaixCAM 用的算丰 MLIR 工具链 |
| pulsar2 | https://pulsar2-docs.readthedocs.io/ | MaixCAM2 用的爱芯 AX620E 工具链 |

---

## 4. RK3588 / RK3576 / RK3568

| 资源 | URL | 说明 |
|---|---|---|
| rknn-toolkit2（新址） | https://github.com/airockchip/rknn-toolkit2 | **必用**，旧址 rockchip-linux 已弃用 |
| rknn-toolkit2 Releases | https://github.com/airockchip/rknn-toolkit2/releases | wheel 包下载 |
| rknn_model_zoo | https://github.com/airockchip/rknn_model_zoo | **★★★ 必看**，YOLO/OCR/人脸/车牌/分割完整示例 |
| rknn-llm | https://github.com/airockchip/rknn-llm | 多模态 + LLM 部署 |
| YOLO11 RKNN 示例 | https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolo11 | convert.py + yolo11.py 直接用 |
| Ultralytics YOLO11 → RKNN | https://docs.ultralytics.com/integrations/rockchip-rknn/ | 高层 API，更简单 |
| RKNN C API 文档 | https://github.com/airockchip/rknn-toolkit2/tree/master/rknpu2/runtime | 板端原生推理 |
| awesome-RK3588 | https://github.com/choushunn/awesome-RK3588 | 资源合集 |
| Ubuntu/Debian 板端镜像 | https://github.com/radxa-build / https://wiki.radxa.com/Rock5/downloads | Radxa Rock5、ArmSoM 等 |
| 社区 YOLO 示例 | https://github.com/ZIFENG278/yolov8_rknn-toolkit2-lite | Lite2 Python 推理参考 |

---

## 5. Jetson Orin Nano Super 8GB

| 资源 | URL | 说明 |
|---|---|---|
| JetPack 6.x | https://developer.nvidia.com/embedded/jetpack | Orin Nano Super 基础环境 |
| TensorRT 文档 | https://docs.nvidia.com/deeplearning/tensorrt/ | trtexec + Python API |
| Ultralytics Jetson 指南 | https://docs.ultralytics.com/guides/nvidia-jetson/ | **首选起点**，已专门覆盖 Orin Nano Super |
| jetson-inference | https://github.com/dusty-nv/jetson-inference | Hello AI World，分类/检测/分割/姿态 |
| jetson-containers | https://github.com/dusty-nv/jetson-containers | **★★★ 必装**，所有 ML 容器一键拉取 |
| Jetson AI Lab | https://www.jetson-ai-lab.com/ | 高阶教程：ViT / VLM / NanoOWL / Live Llava |
| DeepStream SDK | https://developer.nvidia.com/deepstream-sdk | 多路视频流分析 |
| DeepStream-Yolo | https://github.com/marcoslucianops/DeepStream-Yolo | YOLO 接入 DeepStream 的事实标准 |
| NanoOWL | https://github.com/NVIDIA-AI-IOT/nanoowl | Open-Vocabulary 检测 ViT |
| jtop（性能监控） | https://github.com/rbonghi/jetson_stats | `pip install jetson-stats` |
| 社区 Orin Nano Super 项目 | https://github.com/topics/jetson-orin-nano | GitHub 主题页 |

**Orin Nano Super 关键事实**：
- 67 TOPS（相比普通 Orin Nano 提升 1.7×，仅靠固件升级即可获得）
- 8GB 共享 LPDDR5
- JetPack 6.x ships TensorRT **10.x**（注意：TRT 10 的 INT8 在部分算子上有问题，**默认走 FP16**）

---

## 6. 跨平台辅助工具

| 资源 | URL | 用途 |
|---|---|---|
| Netron | https://netron.app/ | **必备**，可视化任何模型 (ONNX/RKNN/TFLite/...) |
| onnxsim | https://github.com/daquexian/onnx-simplifier | `pip install onnxsim`，转换前必跑 |
| onnxruntime | https://onnxruntime.ai/ | PC 上做 ground truth 对比基线 |
| ONNX Runtime Rockchip EP | https://onnxruntime.ai/docs/execution-providers/community-maintained/RKNPU-ExecutionProvider.html | 试验性 |
| ONNX → TensorRT 转换 | https://github.com/onnx/onnx-tensorrt | trtexec 之外的备选 |
| polygraphy | https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy | TRT 模型精度对比利器 |

---

## 7. 数据集与标注

| 资源 | URL | 说明 |
|---|---|---|
| Roboflow | https://roboflow.com/ | 数据集托管 + 标注 + 增广 |
| LabelImg | https://github.com/HumanSignal/labelImg | 离线 YOLO 标注 |
| CVAT | https://github.com/cvat-ai/cvat | 开源标注平台 |
| COCO | https://cocodataset.org/ | 校准集来源 |

---

## 8. 高级参考论文/Blog

- RK3588 NPU 深度评测：https://tinycomputers.io/posts/rockchip-rk3588-npu-benchmarks.html
- RK3588 vs Jetson Orin Nano：https://dev.to/dongpei_liao_8092a14d7c50/rk3588-vs-jetson-orin-nano-real-world-comparison-47j7
- Edge AI with Rockchip NPU：https://tristanpenman.com/blog/posts/2025/07/20/edge-ai-using-the-rockchip-npu/

---

## 9. 紧急情况下的求助渠道

| 平台 | 渠道 |
|---|---|
| K230 | nncase issues、Canaan 论坛 https://developer.canaan-creative.com/forum |
| MaixCAM | Sipeed 论坛 https://bbs.sipeed.com/、Telegram 群 |
| RK3588 | rknn-toolkit2 issues、瑞芯微论坛 https://t.rock-chips.com/ |
| Jetson | NVIDIA Developer Forums https://forums.developer.nvidia.com/c/embedded/jetson-orin-nano |
