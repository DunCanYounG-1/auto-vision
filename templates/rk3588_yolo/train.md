# RK3588 训练 + 转换索引

## 训练（PC）
```bash
yolo train data=mydata\data.yaml model=yolo11n.pt imgsz=640 epochs=100
yolo export model=runs\detect\train\weights\best.pt format=onnx \
    opset=12 simplify=True imgsz=640 dynamic=False
```

## 转换 ONNX → RKNN（x86 Linux 限定）

### 方案 A：Ultralytics 一键（最省事）
```bash
yolo export model=best.pt format=rknn name=rk3588 imgsz=640 int8=True data=mydata\data.yaml
```

### 方案 B：rknn_model_zoo（最优化）
```bash
git clone https://github.com/airockchip/rknn_model_zoo
cd rknn_model_zoo/examples/yolo11/python
python convert.py /path/to/best.onnx rk3588 i8 best.rknn
```
注：rknn_model_zoo 的 convert.py 会做"3 输出"优化，与本目录 postprocess.py 配套。

### 方案 C：本 skill 统一脚本
```bash
python ..\..\scripts\convert.py --target rk3588 --onnx best.onnx \
    --calib ..\..\data\calib\ --imgsz 640
```

## 板端
```bash
python ..\..\scripts\detect.py --host 192.168.1.30 --user rock --password rock \
    --register-as rk3588-lab
python ..\..\scripts\deploy.py --alias rk3588-lab --src .\ --remote /home/rock/yolo\
```
