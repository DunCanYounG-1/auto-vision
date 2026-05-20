# 错误诊断知识库（grep 友好）

> 用法：把报错关键字 grep 这个文件，找根因 + 修复。
> 每条目格式：**报错关键字** → 根因 → 修复 → 引用文档

---

## K230 / nncase / CanMV

### `model version mismatch` (CanMV 加载 kmodel)
- 根因：nncase 转换器版本 ≠ 板端 KPU runtime 版本
- 修复：参考 `references\version_matrix.md` 第 1.2 节，对齐版本（如转换用 2.10.0，板端固件也升 2.10.0 对应版本）
- 文档：https://github.com/kendryte/nncase/releases

### `nncase.kpu` ImportError
- 根因：`nncase_kpu` wheel 未装（pip install nncase 不会自动装 KPU 后端）
- 修复：去 https://github.com/kendryte/nncase/releases 下 `nncase_kpu-2.10.0-py2.py3-none-*.whl` 然后 `pip install xxx.whl`

### `dotnet not found` (nncase 编译时)
- 根因：nncase 2.x 依赖 dotnet-sdk-7
- 修复：
  - Linux: `sudo apt install -y dotnet-sdk-7.0`
  - Windows: `winget install Microsoft.DotNet.SDK.7`

### `unsupported dynamic shape` (nncase compile)
- 根因：ONNX 输入含动态轴（batch=? 或 H/W=?）
- 修复：`yolo export ... dynamic=False imgsz=320` 重新导出

### `imgsz must be multiple of 32` (YOLO export)
- 修复：用 320 / 416 / 640 / 1024，**不能** 480 / 500

### `KPU not enough memory`
- 根因：模型权重 + activation 超出 K230 片上内存
- 修复：用 yolo11n（最小版）；imgsz 改 320；batch 必须 1

---

## MaixCAM / MaixCAM2

### `nn.YOLO11 has no attribute` (MaixPy)
- 根因：MaixPy 固件 < 4.7.0
- 修复：在 MaixVision 中升级固件到 ≥ 4.7.0

### `cvimodel and chip mismatch`
- 根因：转 cvimodel 时 `--chip` 参数错（cv181x vs cv182x）
- 修复：MaixCAM / Pro 用 `cv181x`，看具体设备

### `tpu-mlir Docker pull 慢 / timeout`
- 修复：用国内镜像加速器
  - 阿里云：`registry.cn-hangzhou.aliyuncs.com/sophgo/tpuc_dev:v3.2`

### `pulsar2 calibration_dataset format error`
- 根因：dataset 应是 `.tar` 打包（不是目录）
- 修复：`tar cvf calib.tar data\calib\*.jpg`

### `MaixCAM 与 MaixCAM2 模型不通用`
- 修复：
  - MaixCAM (cv181x): 用 tpu-mlir → cvimodel
  - MaixCAM2 (AX620E): 用 pulsar2 → axmodel
  - 两套工具链完全独立

### `MaixPy nn.YOLO11 detect 返回空`
- 根因：MUD 文件 `mean / scale` 与训练不一致
- 修复：训练时 BGR / RGB？归一化是 /255 还是 ImageNet 均值？反向核对 MUD

---

## RK3588 / RKNN

### `E RKNN: Invalid model`
- 根因：rknn-toolkit2 版本 != librknnrt.so 版本
- 修复：
  - 板上：`sudo apt install --reinstall rknpu2-rk3588`
  - 同时确保转换机 rknn-toolkit2 是同版本
  - 参考 `references\version_matrix.md` 3.2

### `rknn-toolkit2 unsupported platform`
- 根因：在 Windows / Mac / ARM 上跑转换
- 修复：必须用 x86 Linux（Ubuntu 20.04 / 22.04），或 WSL2，或 Docker（`rockchip/rknn-toolkit2`）

### `rknn.build do_quantization=True dataset is None`
- 根因：忘传校准集
- 修复：准备 `calib_list.txt`（每行一张图绝对路径），传给 `dataset=`

### `ModuleNotFoundError: No module named 'rknnlite'` (板端)
- 修复：`sudo apt install python3-rknnlite2`

### RKNN 多核 / 单核 反而更慢
- 根因：模型太小（< 2M 参数），调度开销 > 加速
- 修复：单核 `NPU_CORE_0`；或换更大模型 (yolo11s)

### YOLO RKNN 输出 shape 不对
- 根因：Ultralytics 默认 1 输出，rknn_model_zoo 优化版 3 输出
- 修复：
  - 用 Ultralytics 一键 export 时配套 ultralytics 后处理
  - 用 `rknn_model_zoo/examples/yolo11/` 转换时配套该目录后处理
  - 不要混用

### `Build failed: unsupported operator`
- 根因：模型含 RKNN 不支持算子
- 修复：查 `references\op_support.md` 第 4 节；如 `LayerNorm` 老版本不支持 → 升 rknn-toolkit2 ≥ 2.3

### RK3588 INT8 量化后掉点严重（mAP -5%+）
- 根因：校准集 < 100 张 / 场景偏差大
- 修复：见 `recipes\quantization.md` 第 5 节

---

## Jetson Orin Nano Super / TensorRT

### `Could not load library libcudnn_cnn_infer.so.8`
- 根因：JetPack 6 是 cuDNN 9，老代码硬编码 8
- 修复：升级代码到 cuDNN 9 API；或建软链 `sudo ln -s libcudnn_cnn_infer.so.9 libcudnn_cnn_infer.so.8`（临时）

### `INT8 calibration failed` (TRT 10.x)
- 根因：TRT 10.x 对 YOLO 系列 INT8 兼容差
- 修复：用 FP16（`--fp16`），性能损失小

### `torch.cuda.is_available() == False`
- 根因：装了 PyPI x86 PyTorch
- 修复：用 NVIDIA Jetson 专用 wheel：参考 https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/
- 或用 jetson-containers：`jetson-containers run $(autotag l4t-pytorch)`

### `.engine 跨机器加载失败`
- 根因：TRT engine 绑定 GPU 架构 + TRT 版本，不可移植
- 修复：在每台目标机上重新跑 `trtexec` 生成

### Orin Nano 8GB OOM
- 修复：
  - `sudo systemctl set-default multi-user.target` 关桌面省 1GB
  - 增加 swap：`fallocate -l 8G /swap` + `swapon`
  - 关 ZRAM
  - 模型选 yolo11n / yolo11s

### `nvarguscamerasrc fail to start`
- 根因：MIPI 摄像头驱动 / DTB 错配 / 摄像头未连
- 修复：
  - `dmesg | grep -i imx` 看驱动加载
  - `nvgstcapture-1.0` 测试
  - 检查 sensor mode：`gst-launch-1.0 nvarguscamerasrc sensor-id=0 sensor-mode=2 ...`

### `tegrastats 显示 NPU 0%`
- 根因：模型跑在 GPU 而非 NVDLA（Orin Nano Super 有 2 个 NVDLA）
- 修复：trtexec 加 `--useDLACore=0`；或参考 https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#dla_topic

---

## Ultralytics / 通用 PT → ONNX

### `ImportError: cannot import name 'YOLO' from 'ultralytics'`
- 修复：`pip install -U ultralytics`（需 ≥ 8.2 才有 YOLO11）

### `yolo export format=engine 失败`
- 根因：本机没装 TensorRT
- 修复：在 Jetson 板上 export，或装 TensorRT 后再来

### ONNX 输出节点名变了
- 根因：Ultralytics 版本变了内部结构
- 修复：用 Netron 看真实输出名，传给下游工具的 `--output_names` 参数

### `onnxsim memory leak / hang`
- 修复：升级 `pip install -U onnxsim`；或加 `--no-large-tensor`

---

## ssh-skill / 网络

### `ssh-skill 别名不存在`
- 修复：先用 `detect.py --host xxx --register-as alias` 注册，或手动 `ssh_config_manager_v3.py create`

### `MSYS_NO_PATHCONV 未生效，路径被改成 C:\xxx`
- 根因：Windows MSYS bash 自动转换路径
- 修复：上传/下载命令前必加 `MSYS_NO_PATHCONV=1`

### 板端 SSH 超时
- 修复：
  - 网络通：`ping <ip>`
  - SSH 端口开：`telnet <ip> 22`
  - 跳板机配置：编辑 `~/.ssh/config` 加 `ProxyJump`
  - 长命令：加 `--timeout 300`

### MaixCAM 默认密码改了
- 默认 `root / root`（部分批次 `root` 无密码）
- 改密：`passwd root` 然后 update ssh-skill 别名

---

## 摄像头

### `/dev/video* 不存在`
- 修复：
  - USB UVC 没插 / 没识别：`lsusb` 查
  - 装 v4l-utils：`sudo apt install v4l-utils`，跑 `v4l2-ctl --list-devices`
  - 驱动：MIPI 摄像头需要 DTB 适配

### OpenCV `cv2.VideoCapture(0)` 返回 None
- 修复：
  - 试不同 index：`cv2.VideoCapture(11)` (RK3588 MIPI 常见)
  - 用 GStreamer pipeline：`cv2.VideoCapture("v4l2src device=/dev/video0 ! videoconvert ! appsink", cv2.CAP_GSTREAMER)`
  - 确认 OpenCV 编译了 v4l 支持

### Jetson `gst-launch nvarguscamerasrc` 黑屏
- 根因：摄像头连接 / sensor_mode 错
- 修复：试不同 sensor-mode：`sensor-mode=0..4`；检查 dts 配置

---

## 常见跨平台陷阱

### "我训练时是 BGR 还是 RGB？"
- OpenCV 读图：BGR
- PIL 读图：RGB
- YOLO Ultralytics 内部：RGB
- **部署时** 转换器配置的 `pixel_format` 必须与训练一致

### "归一化是 /255 还是 ImageNet mean/std？"
- YOLO 系列：直接 /255（mean=0, std=255）
- 分类模型常见：ImageNet mean/std
- **转换器的 mean / scale 参数要与训练对齐**

### "为什么板端 FPS 看起来不对？"
- 是否计 IO + 预处理？还是只算纯推理？
- 是否含 NMS 后处理？
- 4 平台 benchmark 时**统一只测纯推理**（`scripts\benchmark.py` 默认这样）

---

## 万能急救步骤

如果一时定位不到根因，按这个顺序逐项排查：

1. **版本对齐**：转换器 / 板端 runtime / 固件版本是否一致？看 `references\version_matrix.md`
2. **ONNX 自检**：用 Netron 打开看动态轴 / 输出名
3. **onnxruntime 跑一遍**：是否 PC 端 ONNX 本身就有问题
4. **校准数据集**：是否 ≥ 200 张？是否覆盖真实场景？
5. **预处理对齐**：BGR/RGB / 归一化 / letterbox 是否与训练一致
6. **板端日志**：`dmesg`、平台特定调试日志
7. **官方 example 跑通**：先用 model zoo 的预训练跑通，再换自己的模型
