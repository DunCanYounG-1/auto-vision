# MaixCAM 训练 + 转换索引

## 训练（PC，Ultralytics）
```bash
yolo train data=mydata\data.yaml model=yolo11n.pt imgsz=320 epochs=100
yolo export model=runs\detect\train\weights\best.pt format=onnx \
    opset=12 simplify=True imgsz=320 dynamic=False
```

## 转换路径

### 最省事：MaixHub 在线转换
1. 上 https://maixhub.com/model/convert
2. 上传 ONNX，选目标设备（MaixCAM / Pro / 2）
3. 等几分钟下载 MUD 包，直接用

### 本地 Docker（MaixCAM / Pro，cvimodel）
```bash
python ..\..\scripts\convert.py --target maixcam --onnx best.onnx \
    --calib ..\..\data\calib\ --imgsz 320
```
内部走 `sophgo/tpuc_dev:v3.2` Docker。

### 本地 Docker（MaixCAM2，axmodel）
```bash
python ..\..\scripts\convert.py --target maixcam2 --onnx best.onnx \
    --calib ..\..\data\calib\ --imgsz 640
```
内部走 `pulsar2:3.0` Docker。

## 上板
```bash
python ..\..\scripts\detect.py --host 192.168.1.20 --user root --password root \
    --register-as maixcam2-lab
python ..\..\scripts\deploy.py --alias maixcam2-lab --src .\ --remote /root/yolo/
```
