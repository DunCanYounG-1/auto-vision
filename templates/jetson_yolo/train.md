# Jetson Orin Nano Super 训练 + 转换索引

## 训练（PC 用 RTX 系列 GPU）
```bash
yolo train data=mydata\data.yaml model=yolo11n.pt imgsz=640 epochs=100
yolo export model=runs\detect\train\weights\best.pt format=onnx \
    opset=12 simplify=True imgsz=640 dynamic=False
```

## 板上生成 TRT engine（必须在 Jetson 上跑）

### 方案 A：Ultralytics 一键
```bash
# 把 best.onnx 拷到板上
yolo export model=best.onnx format=engine half=True imgsz=640 device=0
```

### 方案 B：trtexec
```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=best.onnx \
    --saveEngine=best.engine \
    --fp16 \
    --memPoolSize=workspace:1024
```

### 方案 C：本 skill 统一脚本
```bash
python ..\..\scripts\convert.py --target jetson --onnx best.onnx --fp16 --imgsz 640
```

## INT8（不推荐）
TRT 10.x 在 YOLO 系列上 INT8 不稳定，建议 FP16。

如确需 INT8，参考：
- https://docs.ultralytics.com/integrations/tensorrt/
- 准备 ≥ 500 张校准图
- 用 polygraphy 做精度对比

## 上板
```bash
python ..\..\scripts\detect.py --host 192.168.1.40 --user jetson --password jetson \
    --register-as jetson-dev
python ..\..\scripts\deploy.py --alias jetson-dev --src .\ --remote /home/jetson/yolo\
```
