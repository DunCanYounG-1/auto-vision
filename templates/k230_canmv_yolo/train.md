# K230 训练 + 转换索引

## 训练
跑 PC，用 Ultralytics 即可（与所有平台一致）：
```bash
pip install ultralytics
yolo train data=mydata\data.yaml model=yolo11n.pt imgsz=320 epochs=100 batch=16 device=0
```

## 导出 ONNX
```bash
yolo export model=runs\detect\train\weights\best.pt format=onnx \
    opset=12 simplify=True imgsz=320 dynamic=False
```

## ONNX → kmodel

### 方案 A：用官方脚本（最稳）
```bash
wget https://kendryte-download.canaan-creative.com/developer/k230/yolo_files/test_yolo11.zip
unzip test_yolo11.zip
# 编辑 config.yaml：onnx 路径、类别数、imgsz
python convert.py
```

### 方案 B：用本 skill 统一脚本
```bash
python ..\..\scripts\convert.py --target k230 --onnx best.onnx \
    --calib ..\..\data\calib\ --imgsz 320
```

### 方案 C：nncase Python API（最灵活）
参考：
- https://github.com/kendryte/nncase/blob/master/examples/user_guide/k230_simulate-ZH.ipynb
- https://github.com/kendryte/K230_training_scripts

## 上板
```bash
# 注册 ssh-skill 别名（如果板子有 SSH）
python ..\..\scripts\detect.py --host 192.168.1.10 --register-as k230-01

# 部署
python ..\..\scripts\deploy.py --alias k230-01 \
    --src .\ --remote /sdcard/yolo\
```

或直接 SD 卡复制（最简单）。
